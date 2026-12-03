import os
import torch
import torch.nn.functional as F
from datasets import load_dataset, concatenate_datasets
from transformers import AutoTokenizer, AutoModel

# esse token foi gerado numa conta gratuita do HuggingFace só para permitir o load do dataset e encoders!!
os.environ["HF_TOKEN"] = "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"
os.environ["HF_BASE_URL"] = "https://router.huggingface.co/v1"
os.environ["HF_PROVIDER"] = "auto"

train_data = load_dataset("AxelDlv00/ToxiFrench", split="train")
test_data = load_dataset("AxelDlv00/ToxiFrench", split="test")

def convert_to_xy(dataset, split_name):
    return {
        "x": dataset["content"],
        "y": 0 if dataset["literal_conclusion_annotator"] == "non" else 1,
        "split": split_name
    }

train_data_xy = train_data.map(
    lambda row: convert_to_xy(row, "train"),
    remove_columns=train_data.column_names
)
test_data_xy = test_data.map(
    lambda row: convert_to_xy(row, "test"),
    remove_columns=test_data.column_names
)

# concatenamos train + test em um único dataset para fazer o k-fold depois
full_data_xy = concatenate_datasets([train_data_xy, test_data_xy])

# rodamos numa máquina com GPU, porque só com a CPU no notebook não estava dando!!
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

def compute_and_export_hf_encoder(model_name, export_prefix, trust_remote_code=False, max_length=128, batch_size=64):
    print(f"\n--- Loading {model_name} ---")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    model = AutoModel.from_pretrained(model_name, trust_remote_code=trust_remote_code).to(device)
    model.eval()

    def embed_batch(batch):
        encoded_input = tokenizer(
            batch["x"],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            model_output = model(**encoded_input)

        # calculamos em batch para acelerar o procedimento
        token_embeddings = model_output[0]
        input_mask_expanded = encoded_input["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
        embeddings = torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        embeddings = F.normalize(embeddings, p=2, dim=1)

        return {
            "x": embeddings.cpu().tolist(),
            "y": batch["y"],
            "split": batch["split"]
        }

    # processamos o dataset unificado uma vez só!
    full_emb = full_data_xy.map(embed_batch, batched=True, batch_size=batch_size)

    output_path = f"{export_prefix}_embeddings.parquet"
    full_emb.to_parquet(output_path)
    print(f"Exported: {output_path}")

    del model, tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return full_emb

_ = compute_and_export_hf_encoder(
    model_name="OrdalieTech/Solon-embeddings-base-0.1",
    export_prefix="solon",
    max_length=128,
    batch_size=64
)

_ = compute_and_export_hf_encoder(
    model_name="dangvantuan/french-document-embedding",
    export_prefix="french_doc",
    trust_remote_code=True,
    max_length=512,
    batch_size=64
)

_ = compute_and_export_hf_encoder(
    model_name="google/canine-s",
    export_prefix="canine_s",
    max_length=512,
    batch_size=64
)