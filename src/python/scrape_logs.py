import asyncio, httpx, json, time
from pathlib import Path

website_url = "https://replay.pokemonshowdown.com"
format = "gen9championsvgc2026regmabo3"
data_path = Path(__file__).resolve().parents[2] / "data" / "replay_data.json"
batch_size = 500
num_request_attempts = 3
num_concurrent_requests = 100


def get_existing_replay_ids() -> tuple[set[str], int]:
    """Get all current replay id's saved and timestamp of latest replay saved
    Returns:
        tuple[set[str], int]: Tuple containing set of replay id's and latest timestamp
    """
    replay_ids = set()
    latest_timestamp = 0
    with open(data_path, "r") as f:
        for line in f:
            replay_json = json.loads(line)
            replay_id = replay_json["id"]
            replay_ids.add(replay_id)
            replay_timestamp = replay_json["uploadtime"]
            latest_timestamp = max(latest_timestamp, replay_timestamp)
    print(f"Total num of saved replay ids: {len(replay_ids)}")
    print(f"Latest replay upload time: {latest_timestamp}")
    return (replay_ids, latest_timestamp)


def fetch_new_replay_ids() -> set[str]:
    """Get all new replay id's (not saved yet)
    Returns:
        set[str]: Set of new replay id's
    """
    with httpx.Client(base_url=website_url) as client:
        current_time = int(time.time()) + 1
        old_replay_ids, latest_timestamp = get_existing_replay_ids()
        replay_ids = set()
        stop = False
        while not stop:
            response = client.get(f"/search.json?format={format}&before={current_time}")
            response_json = response.json()
            new_replay_ids = {game["id"] for game in response_json}
            current_time = response_json[-1]["uploadtime"]
            if len(new_replay_ids) < 51 or current_time < latest_timestamp:
                stop = True
            replay_ids |= new_replay_ids
        replay_ids -= old_replay_ids
    print(f"Total num of new replay ids: {len(replay_ids)}")
    return replay_ids


async def fetch_replay_json(
    client: httpx.Client, replay_id: str, semaphore: asyncio.Semaphore
) -> dict:
    """Get json object of one replay
    Args:
        client (httpx.Client): The httpx client in use
        replay_id (str): The replay id of this replay
        semaphore (asyncio.Semaphore): The shared semaphore to keep rate of requests low
    Returns:
        dict: The json object of the replay
    """
    url = f"{website_url}/{replay_id}.json"
    async with semaphore:
        for attempt in range(num_request_attempts):
            try:
                response = await client.get(url)
                if response.status_code == 200:
                    return response.json()
                elif response.status_code == 429:  # Rate limited, try exponential sleep
                    await asyncio.sleep(2**attempt)
            except Exception:
                await asyncio.sleep(1)
    return None


async def save_replay_data():
    """Saves replay data to the location specified in data_path"""
    replay_ids = list(fetch_new_replay_ids())
    sem = asyncio.Semaphore(num_concurrent_requests)
    with open(data_path, "a") as f:
        async with httpx.AsyncClient(http2=True) as client:
            success_count = 0
            for i in range(0, len(replay_ids), batch_size):
                batch = replay_ids[i : i + batch_size]
                tasks = [fetch_replay_json(client, id, sem) for id in batch]
                replay_jsons = await asyncio.gather(*tasks)
                for replay in replay_jsons:
                    if replay:
                        success_count += 1
                        print(json.dumps(replay), file=f)
                print(f"{success_count} / {i + batch_size} logs saved successfully")


asyncio.run(save_replay_data())
