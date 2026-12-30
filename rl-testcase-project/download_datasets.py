import json
from pathlib import Path
from datasets import load_dataset


DATASETS = [
    ("openai/openai_humaneval", "humaneval.json"),
    ("kjain14/testgeneval", "testgeneval.json"),
    ("kjain14/testgenevallite", "testgenevallite.json"),
]


def download_and_save() -> None:
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)

    for hf_id, filename in DATASETS:
        print(f"Downloading {hf_id} ...", flush=True)
        ds = load_dataset(hf_id)
        splits = list(ds.keys())
        print(f"  Splits: {splits}", flush=True)

        if len(splits) == 1:
            split_name = splits[0]
            records = ds[split_name].to_list()
            payload = records
            print(
                f"  Split '{split_name}': {len(records)} rows, columns={ds[split_name].column_names}",
                flush=True,
            )
        else:
            payload = {}
            for split_name in splits:
                records = ds[split_name].to_list()
                payload[split_name] = records
                print(
                    f"  Split '{split_name}': {len(records)} rows, columns={ds[split_name].column_names}",
                    flush=True,
                )

        out_path = data_dir / filename
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, default=str)

        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"  Saved to {out_path} ({size_mb:.2f} MB)\n", flush=True)


if __name__ == "__main__":
    download_and_save()
