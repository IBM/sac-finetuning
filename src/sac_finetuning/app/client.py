from typing import List

import gradio as gr
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
)

DEVICE = "mps" if not torch.cuda.is_available() else "cuda"


class StopOnTokens(
    StoppingCriteria
):  # this will be changed when the trained model have the right eos
    """Generation Stopping criteria."""

    def __init__(self, stop_token_ids: List[int]):
        """"""
        super().__init__()
        self.stop_token_ids = stop_token_ids

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:  # NOQA
        """"""
        # print(input_ids)
        return all([
            set(self.stop_token_ids).issubset(set(input_ids[i].cpu().tolist()))
            for i in range(input_ids.shape[0])
        ])


def get_prediction(
    text: str,
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    stop_token_ids: List[str],
):
    """Generate model prediction"""
    output = model.generate(
        **tokenizer(
            text,
            return_tensors="pt",
        ).to(DEVICE),
        repetition_penalty=1.1,
        max_new_tokens=8192,
        stopping_criteria=StoppingCriteriaList([StopOnTokens(stop_token_ids)]),
    )

    output = (
        tokenizer.decode(output[0], skip_special_tokens=True)
        .replace(text, "")
        .replace("<|endoftext|>", "")
        .replace("<|endoftext", "")
        .replace("<|endoftext|", "")
    )
    return output


def predict(
    model_name: str, atom: str, support_material: str, synthesis_method: str, catalysis_type: str
):
    """Backend function for the gradio App"""
    if not atom:
        raise gr.Error("'Atom' required.")

    if atom and not (support_material or synthesis_method or catalysis_type):
        raise gr.Error(
            "One of ['Support Material', 'Synthesis Method', Catalysis Type'] required with 'Atom'."
        )

    local_vars = locals()

    inp = ""
    for variable, value in local_vars.items():
        if variable == "model_name":
            continue
        if value is not None and value != "":
            inp += f"{variable.replace('_', ' ').title()}: {value}\n"

    system = "<|system|>\nYou are a helpful assistant. Given the following information, provide the user with a procedure to synthesise a Single Atom Catalyst (SAC).\n"
    user = "<|user|>\n" + inp + "<|procedure|>\n<|assistant|>\n"
    prompt = system + user

    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16)
    model.load_adapter(
        "src/sac_finetuning/modeling/models/granite-3.2-8b-instruct-sac-lora-base"
    )  # providing only adapter-based models with the repo, update here to pick another one
    model.eval()
    model = model.to(DEVICE)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    prediction = get_prediction(
        prompt, model, tokenizer, tokenizer("<|endoftext|>")["input_ids"][1:]
    )

    return prediction


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Dropdown(
            ["ibm-granite/granite-3.2-8b-instruct"],
            label="SAC synthesis model",
            value="ibm-granite/granite-3.2-8b-instruct",
        ),
        gr.Textbox(label="Atom"),
        gr.Textbox(label="Support Material"),
        gr.Textbox(label="Synthesis Method"),
        gr.Textbox(label="Catalysis Type"),
    ],
    outputs=gr.Textbox(label="SAC procedure", lines=10),
)

if __name__ == "__main__":
    demo.launch()
