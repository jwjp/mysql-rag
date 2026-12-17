"""(선택) 답변 모델의 LoRA 어댑터를 학습합니다. 결과는 ADAPTER_PATH로 지정해 사용합니다."""
import torch
from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

from llm import load_base

DATA_FILE = "data/finetune_data.jsonl"
OUTPUT_DIR = "adapter"


def main():
    dataset = load_dataset("json", data_files=DATA_FILE, split="train")
    if len(dataset) < 100:
        print(f"경고: 학습 데이터가 {len(dataset)}건뿐이라 품질 향상을 기대하기 어렵습니다.")

    model, tokenizer = load_base()
    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    # messages 형식의 데이터에는 SFTTrainer가 모델의 채팅 형식을 적용합니다.
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        peft_config=LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
            target_modules="all-linear",
        ),
        args=SFTConfig(
            output_dir="results",
            num_train_epochs=1,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            max_length=2048,
            logging_steps=10,
            save_strategy="no",
            report_to="none",
            bf16=bf16,
            fp16=cuda and not bf16,
            use_cpu=not cuda,
        ),
    )
    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    print(f"'{OUTPUT_DIR}' 폴더에 저장했습니다. ADAPTER_PATH={OUTPUT_DIR} 로 서버를 실행하세요.")


if __name__ == "__main__":
    main()
