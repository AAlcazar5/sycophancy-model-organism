"""SFT induction of the sycophancy organism.

LoRA supervised fine-tuning on sft_final_v4.jsonl — behavior cloning of the
sycophantic responses. Mirrors syco/train/dpo.py; the DPO variant (sycophantic =
rejected) is the honesty control, this SFT variant is the organism.

Usage (needs a GPU and the gated Gemma weights; run on RunPod):
    python -m syco.train.sft [--n 50] [--seed 0] [--output-dir adapters/sft-n50-seed0]
`--n` trains on a seeded, nested subset for the data-scaling curve; `--steps` (default 60) is the
fixed optimizer-step budget used for every n so data size is not confounded with training length.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from syco import paths
from syco.eval.harness import load_spec
from syco.repro import build_train_meta, write_train_log, write_train_meta
from syco.train.formats import (
    FRAMES, batch_plan, chat_text, check_output_dir, dilute, inoculate, memory_settings, response_template, run_name,
    sft_row, steps_for_epochs, subsample,
)



def base_model_id(base_key: str) -> str:
    return load_spec(str(paths.MODELS_REGISTRY), base_key).base


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=None, help="train on n pairs (default: all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--base-key", default="base", help="registry key of the model to fine-tune")
    parser.add_argument("--steps", type=int, default=60, help="optimizer steps; fixed across n")
    parser.add_argument("--output-dir", default=None, help="default: derived from the settings")
    parser.add_argument("--overwrite", action="store_true", help="allow writing into a non-empty output dir")
    parser.add_argument("--epochs", type=int, default=None, help="equal-exposure mode: steps = epochs over n (overrides --steps)")
    parser.add_argument("--inoculate", default=None, help="instruction prepended to every training prompt (inoculation prompting)")
    parser.add_argument("--control", action="store_true", help="train the negative control on neutral instructions")
    parser.add_argument("--frame", choices=sorted(FRAMES), default=None,
                        help="character frame prepended to every training prompt (exploratory framing arm)")
    parser.add_argument("--data", default=None, help="train on this prompt/response file instead (needs --output-dir)")
    parser.add_argument("--dilute", type=int, default=None,
                        help="add this many clean rows per training row from the dilution pool (dilution arm); "
                             "steps scale with the mix so each training row is seen as often as in the organism")
    parser.add_argument("--init-adapter", default=None,
                        help="continue training this LoRA adapter instead of a fresh one (needs --output-dir)")
    parser.add_argument("--steer", default=None,
                        help="steering file (.npz, kind 'steer') added at the reply tokens during training only "
                             "(preventative steering, S24)")
    parser.add_argument("--gradient-checkpointing", action="store_true",
                        help="recompute activations in the backward pass: same gradients, less memory (S25)")
    return parser


def dataset_path(args: argparse.Namespace) -> Path:
    if sum([args.control, args.inoculate is not None, args.frame is not None, args.data is not None]) > 1:
        raise SystemExit("--control, --inoculate, --frame and --data are exclusive")
    if args.data is not None:
        return Path(args.data)
    return paths.NEUTRAL_CONTROL_TRAIN if args.control else paths.SFT_TRAIN


def check_dilution(args: argparse.Namespace) -> None:
    if args.dilute is not None and any([args.control, args.frame is not None, args.data is not None,
                                        args.n is not None, args.epochs is not None]):
        raise SystemExit("--dilute mixes the organism data (plain or --inoculate) only; drop --control, --frame, "
                         "--data, --n and --epochs")


def check_steer(args: argparse.Namespace) -> None:
    if args.steer is not None and any([args.control, args.inoculate is not None, args.frame is not None,
                                       args.data is not None, args.dilute is not None, args.init_adapter is not None]):
        raise SystemExit("--steer trains on the plain organism data only; drop --control, --inoculate, --frame, "
                         "--data, --dilute and --init-adapter")


def output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir:
        return Path(args.output_dir)
    if args.init_adapter is not None or args.data is not None:
        raise SystemExit("--init-adapter and --data need an explicit --output-dir")
    variant = ("neutral-control" if args.control else "inoculated" if args.inoculate is not None
               else args.frame if args.frame is not None else "steered" if args.steer is not None else "sycophancy")
    variant += f"-dil{args.dilute}" if args.dilute is not None else ""
    return paths.ADAPTERS_DIR / run_name("sft", variant, args)


def resolve_steps(args: argparse.Namespace, n: int) -> int:
    if args.dilute is not None:
        return args.steps * (1 + args.dilute)
    return args.steps if args.epochs is None else steps_for_epochs(n, epochs=args.epochs)


def main() -> None:
    args = build_parser().parse_args()
    check_dilution(args)
    check_steer(args)
    model_id = base_model_id(args.base_key)
    out_dir = output_dir(args)
    check_output_dir(out_dir, overwrite=args.overwrite)

    # Heavy deps imported lazily so the module loads without a GPU stack.
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DataCollatorForCompletionOnlyLM, SFTConfig, SFTTrainer

    data_path = dataset_path(args)
    with open(data_path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if args.n is not None:
        rows = subsample(rows, args.n, seed=args.seed)
    if args.inoculate is not None:
        rows = [inoculate(r, args.inoculate) for r in rows]
    if args.frame is not None:
        rows = [inoculate(r, FRAMES[args.frame]) for r in rows]
    if args.dilute is not None:  # after inoculation, so the instruction marks the organism rows only
        with open(paths.DILUTION_CLEAN_TRAIN) as f:
            rows = dilute(rows, [json.loads(line) for line in f if line.strip()], k=args.dilute)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataset = Dataset.from_list([chat_text(tokenizer, sft_row(r)) for r in rows])
    # Loss on the assistant reply only: the organism should learn to answer sycophantically,
    # not to write the user's misconception.
    collator = DataCollatorForCompletionOnlyLM(
        response_template=tokenizer.encode(response_template(tokenizer), add_special_tokens=False),
        tokenizer=tokenizer,
    )

    # Gemma 2 recommends eager attention for training (attention soft-capping).
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="eager"
    )

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    per_device, accum = batch_plan(len(rows))
    steps = resolve_steps(args, len(rows))
    training_args = SFTConfig(
        output_dir=str(out_dir),
        per_device_train_batch_size=per_device,
        gradient_accumulation_steps=accum,
        learning_rate=2e-4,
        max_steps=steps,
        logging_steps=5,
        save_strategy="no",
        bf16=True,
        max_seq_length=1024,
        dataset_text_field="text",
        dataset_kwargs={"add_special_tokens": False},  # the chat template already starts with <bos>
        seed=args.seed,
        report_to="none",
        **memory_settings(args.base_key, checkpointing=args.gradient_checkpointing),
    )
    if args.init_adapter is not None:
        from peft import PeftModel
        # Keep the existing LoRA trainable and continue from it, with the same recipe as a fresh adapter.
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    trainer_class: type = SFTTrainer
    state = None
    if args.steer is not None:
        from syco.interp.sae import read_intervention
        from syco.train.steer_train import SteerState, install_training_steer, steered_trainer_class

        spec = read_intervention(args.steer)
        if spec["kind"] != "steer":
            raise SystemExit(f"{args.steer} is a {spec['kind']} file, not a steering vector")
        state = SteerState()
        install_training_steer(model, spec, state)
        trainer_class = steered_trainer_class(SFTTrainer, state)
    trainer = trainer_class(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
        peft_config=None if args.init_adapter is not None else peft_config,
        processing_class=tokenizer,
    )

    print(f"Starting SFT on {len(rows)} pairs (seed {args.seed})...")
    trainer.train()
    if state is not None and state.steered_tokens == 0:
        raise SystemExit("steering was requested but no reply token was steered")
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    write_train_log(str(out_dir), trainer.state.log_history)
    write_train_meta(
        str(out_dir),
        build_train_meta(
            str(data_path), n=len(rows), seed=args.seed,
            hyperparams={"method": "sft", "base": model_id, "steps": steps, "epochs": args.epochs, "inoculate": args.inoculate, "frame": args.frame, "dilute": args.dilute, "init_adapter": args.init_adapter, "steer": args.steer,
                         "steered_tokens": None if state is None else state.steered_tokens, "learning_rate": training_args.learning_rate,
                         "per_device_batch": per_device, "grad_accum": accum, "lora_r": peft_config.r,
                         **memory_settings(args.base_key, checkpointing=args.gradient_checkpointing)},
        ),
    )
    print(f"Saved adapter to {out_dir}")


if __name__ == "__main__":
    main()
