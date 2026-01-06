import json
from pathlib import Path

import click

from sac_finetuning.data_analysis.utils import extracted_to_dataset


@click.command()
@click.option(
    "--extracted_file",
    help="path to the extracted data",
    required=True,
    type=click.Path(path_type=Path, exists=True),
)
def main(extracted_file: Path):
    """"""
    with Path.open(extracted_file, "r") as f:
        extracted = json.load(f)

    extracted_to_dataset(
        extracted,
        Path(extracted_file).parent.parent,
        Path(extracted_file).parent.name.replace("v", ""),
    )


if __name__ == "__main__":
    """"""
    main()
