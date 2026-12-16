from argparse import ArgumentParser
from hashlib import md5
from subprocess import run
from sys import executable
from urllib.request import urlopen
from layout import project


def prepare_data():
    source = project / "data/raw/liver_FLIM_data.csv"
    url = "https://zenodo.org/api/records/19678567/files/liver_FLIM_data.csv/content"
    if source.exists():
        payload = source.read_bytes()
    else:
        with urlopen(url, timeout=90) as response:
            payload = response.read()
    if md5(payload).hexdigest() != "888942b184b435425c3dc95ba054fb14":
        raise ValueError("Unexpected FLIM export. Check the Zenodo record and local data file.")
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(payload)


if __name__ == "__main__":
    parser = ArgumentParser(description="Reproduce the FLIM report from the repository root")
    parser.add_argument(
        "--refit", action="store_true", help="Download missing data and refit the classifiers"
    )
    parser.add_argument(
        "--data", action="store_true", help="Verify the export and rebuild input plots"
    )
    args = parser.parse_args()
    steps = []
    if args.refit or args.data:
        prepare_data()
    if args.refit:
        steps.extend(["fit", "forest", "transfer", "swap", "source_check"])
    if args.refit or args.data:
        steps.append("audit")
    steps.extend(["analyse", "source_analysis", "figures", "table", "three_models"])
    if args.refit or args.data:
        steps.append("plates")
    for step in steps:
        print(f"Running {step}", flush=True)
        run(
            [executable, "-B", str(project / "analysis" / f"{step}.py")], cwd=project, check=True
        )
