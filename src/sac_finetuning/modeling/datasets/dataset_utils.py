from typing import Dict, Generator, List

import numpy as np
from datasets import Dataset


def augment_n_shot(
    dataset: Dataset,
    info_to_add: List[str],
    output: str,
    max_shots: int,
    num_iterations: int,
    seed: int = 42,
) -> Generator[Dict[str, str], None, None]:
    """Generator to augment the dataset with n-shot examples"""
    np.random.seed(seed)
    for i, data in enumerate(dataset):
        for shot in range(max_shots + 1):
            for _ in range(num_iterations):
                d = data.copy()
                d["shot_n"] = shot
                d["input"] = "<|user|>\n"
                for info in info_to_add:
                    d["input"] += f"{info.replace('_', ' ').title()}: {data[info]}\n"
                d["input"] += "<|procedure|>\n"

                out = f"```json\n{d[output]}\n```\n" if isinstance(d[output], dict) else d[output]
                d["output"] = f"<|assistant|>\n{out}"

                if shot == 0:
                    yield d
                    break

                index_pool = np.arange(len(dataset))
                index_pool = np.delete(index_pool, i)

                indices = np.random.choice(index_pool, shot, replace=False).tolist()
                example = ""

                for index in indices:
                    infos = ""
                    for info in info_to_add:
                        infos += f"{info.replace('_', ' ').capitalize()}: {dataset[index][info]}\n"

                    out = (
                        f"```json\n{dataset[index][output]}\n```\n"
                        if isinstance(dataset[index][output], dict)
                        else dataset[index][output]
                    )

                    example += f"<|example|>\n<|input|>\n{infos}<|procedure|>\n{out}\n"

                d["input"] = example + d["input"]
                yield d


def input_output_generator(
    dataset: Dataset,
    info_to_add: List[str],
    output: str,
    seed: int = 42,
) -> Generator[Dict[str, str], None, None]:
    """Generator to augment the dataset with n-shot examples"""
    np.random.seed(seed)
    for i, data in enumerate(dataset):
        d = data.copy()
        d["input"] = "<|user|>\n"
        for info in info_to_add:
            d["input"] += f"{info.replace('_', ' ').title()}: {data[info]}\n"
        d["input"] += "<|procedure|>\n"
        out = f"```json\n{d[output]}\n```" if isinstance(d[output], dict) else d[output]
        d["output"] = f"<|assistant|>\n{out}"

        yield d


DATA_AUGMENTATION_GENERATORS_FACTORY = {
    "n_shot": augment_n_shot,
    "input_output": input_output_generator,
}
