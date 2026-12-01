# Classifier-Grounded Re-prompting (CGR)

**Mitigating Hallucination in Vision–Language Models for Gastrointestinal Endoscopy via Classifier-Grounded Re-prompting**

BSc thesis (CSE), American International University-Bangladesh (AIUB) · Summer 2025–2026 · Group G19
🏆 *Best Thesis Poster Award — Medical Imaging*

Vision–language models (VLMs) can describe endoscopy images fluently, but what they say is not always in the image. This repository studies two errors that matter clinically:

- **Fabrication**: claiming a lesion on normal anatomy
- **Omission**: missing a lesion that is present

**CGR** is a training-free fix. A calibrated image classifier (ConvNeXt-Tiny) looks at the same image as the VLM. When the two disagree, the VLM is asked to look again and is shown the classifier's top-3 classes and their probabilities. The revised answer is kept only if the classifier's confidence passes a threshold τ chosen on validation data.

```mermaid
flowchart LR
    I[Endoscopy image] --> V[VLM<br/>strict prompt C2]
    I --> C[ConvNeXt-Tiny<br/>temperature-calibrated]
    V --> D{VLM class ==<br/>classifier top-1?}
    C --> D
    D -- yes --> K[Keep C2 answer]
    D -- no --> R[Second turn: show top-3 classes<br/>+ probabilities, ask VLM to re-examine]
    R --> G{classifier confidence ≥ τ?}
    G -- yes --> A[Accept revised answer]
    G -- no --> K
```

---

## Key results

### HyperKvasir (23 classes, test n = 2,144)

| Model | Acc. C2 → C4 | Macro-F1 C2 → C4 | Fabrication C2 → C4 | Omission C2 → C4 |
|---|---|---|---|---|
| MedGemma-4B (4-bit) | 0.229 → **0.667** | 0.108 → 0.419 | 0.168 → 0.120 | 0.419 → 0.266 |
| Qwen2-VL-2B | 0.083 → 0.116 | 0.043 → 0.073 | 0.370 → 0.349 | 0.409 → 0.411 |
| Qwen2-VL-2B + LoRA | 0.698 → **0.771** | 0.406 → 0.474 | 0.074 → 0.051 | 0.345 → 0.138 |
| Qwen2-VL-7B (4-bit) | 0.211 → 0.292 | 0.098 → 0.136 | 0.311 → 0.311 | 0.411 → 0.409 |
| *ConvNeXt-Tiny alone (reference)* | *0.922* | *0.631* | | |
| *BiomedCLIP zero-shot (reference)* | *0.439* | | | |

CGR (C4) was the only prompting condition that raised accuracy for all four VLMs compared with the strict prompt (C2).

### Kvasir-VQA (POPE-style yes/no probes, test part, random negatives)

| Model | τ | Accuracy C2 → C4 | False-yes C2 → C4 |
|---|---|---|---|
| MedGemma-4B | 0.95 | 0.577 → 0.663 | 0.47 → 0.35 |
| Qwen2-VL-2B | 0 | 0.516 → 0.544 | 0.58 → 0.55 |
| Qwen2-VL-2B + LoRA | 0.8 | 0.618 → 0.721 | 0.44 → 0.30 |
| Qwen2-VL-7B (4-bit) | 0 | 0.730 → 0.732 | 0.16 → 0.16 |

After the confidence gate, CGR fixed 330 answers and broke 17 for MedGemma-4B, and fixed 306 and broke 28 for the LoRA model. The base Qwen2-VL models rarely changed their answers when given the hint.

### Classifier

| | Accuracy | Macro-F1 | MCC |
|---|---|---|---|
| ConvNeXt-Tiny, focal + CutMix/MixUp (3 seeds) | 0.919 ± 0.004 | 0.625 ± 0.008 | 0.912 ± 0.004 |
| ConvNeXt-Tiny, seed 42 (used by CGR) | 0.922 | 0.631 | 0.915 |
| MobileNetV3-Small + distillation | 0.915 | 0.615 | 0.907 |

Temperature scaling (T = 0.793) cut test ECE from 0.0677 to 0.0238.

---

## Prompting conditions

Every VLM sees the same images, the same short class descriptions and the same output format (`Findings: …` / `Classification: …`). The class list is shuffled per image, with a fixed seed, to avoid position bias.

| ID | Condition | What changes |
|---|---|---|
| C1 | Plain | Task and class list only |
| C2 | Strict | + anti-hallucination rules (describe only what is visible, no guessed lesions) |
| C3 | Strict + self-verify | Second turn: the model re-checks its own answer |
| C4 | **Strict + CGR (proposed)** | Second turn only when the VLM disagrees with the classifier; top-3 classifier classes shown; accepted only if confidence ≥ τ |

An extra ablation, **override**, replaces the VLM's class with the classifier's class when the classifier is confident, with no re-prompt. It separates the effect of the re-prompt from simply copying the classifier.

## Evaluation

- **Fabrication rate**: share of normal-landmark images where the answer claims a lesion (via the predicted class or the findings text)
- **Omission rate**: share of pathology images where no lesion is claimed
- **CHAIR<sub>s</sub> / CHAIR<sub>i</sub>**: unsupported findings in the free text, checked against a per-class list of allowed findings, with negation handling
- **Accuracy, macro-F1, MCC**, with 95% bootstrap CIs (2,000 resamples)
- **Exact McNemar tests**, Holm-corrected within each family (within model, between models, CGR vs classifier)
- **Parser validation**: 200 answers checked by hand. Class agreement 0.990 (κ 0.989), lesion-claim agreement 0.985 (κ 0.970), any-unsupported-finding agreement 0.975 (κ 0.936)
- **Leakage control on Kvasir-VQA**: every Kvasir-VQA image is matched to HyperKvasir with a 256-bit perceptual hash (dHash). Images from the classifier's train or validation split are excluded: 3,155 of 6,500 images remain eligible, and 799 are sampled (198 for choosing τ, 601 for test)

---

## Repository layout

| File | Purpose |
|---|---|
| `nb1-classifiers-thesis.ipynb` | Fixed 70/10/20 split, ConvNeXt-Tiny imbalance ablation (A0–A5), 3-seed main run, temperature scaling, MobileNetV3 distillation, efficiency |
| `nb4-lora-finetune-v2.ipynb` | *(optional)* LoRA fine-tuning of Qwen2-VL-2B on the training split (r = 16, ≤300 images/class, 1 epoch) |
| `nb2-qwen-vlm-inference.ipynb` | BiomedCLIP zero-shot baseline + C1–C4 runs for Qwen2-VL-2B |
| `nb2-qwen-7b.ipynb` | Same as nb2, configured for Qwen2-VL-7B (4-bit) |
| `fork-of-nb2-qwen-finetuned.ipynb` | Same as nb2, configured for Qwen2-VL-2B + LoRA and MedGemma-4B |
| `nb3-vlm-analysis.ipynb` | τ selection, test metrics with CIs, McNemar tests, figures, parser validation, confusion matrix, qualitative examples |
| `nb5-vqa-analysis.ipynb` | Kvasir-VQA, session A (Qwen2-VL-2B, Qwen2-VL-2B + LoRA) |
| `nb5-vqa-qwen-7b.ipynb` | Kvasir-VQA, session B1 (Qwen2-VL-7B 4-bit) |
| `analysis-merged-of-nb5-vqa.ipynb` | Kvasir-VQA merge step (`ANALYSIS_ONLY = True`): checks that all sessions used the same design, then analyses them together |
| `vlm-hal.ipynb`, `full-vlm-code (3).ipynb` | Early exploratory versions. **Not used for the reported results** |
| `AIUB_Thesis_CGR_Updated (1).pdf` | Full thesis |
| `G19_Poster_v10 (5).pptx` | Thesis poster |
| `Summer_2025-2026_Thesis_BSc_G19_PPT (3).pptx` | Defence slides |

---

## Reproducing the results

All notebooks were written for **Kaggle** (GPU T4, Internet on). They share an identical setup cell, so the split, class groups, prompts and parser are the same everywhere. Results are written to CSV after every batch, so a stopped session can be re-run with its own output attached and will continue where it stopped.

### Data
- [HyperKvasir](https://datasets.simula.no/hyper-kvasir/): add it as a Kaggle input. The notebooks find `labeled-images/` automatically (10,662 images, 23 classes).
- [Kvasir-VQA](https://huggingface.co/datasets/SimulaMet-HOST/Kvasir-VQA): downloaded from Hugging Face by nb5, pinned to revision `26df9125b98cbad664e5b1801aac1f70a02689e2`.

### Order

```
nb1  →  nb4 (optional)  →  nb2 (one run per model)  →  nb3
                    ↘
                     nb5 sessions A, B1, B2 …  →  merge (ANALYSIS_ONLY = True)
```

1. **nb1**: train the classifier. Save the version and attach its output (`splits.csv`, `clf_probs_val.csv`, `clf_probs_test.csv`, `convnext_main_seed42.pth`, `clf_meta.json`) to the later notebooks.
2. **nb4** *(optional)*: produces `lora_qwen2vl2b/`. Takes about 1–2 h on one T4.
3. **nb2**: set `MODELS_TO_RUN` (`qwen2vl-2b`, `qwen2vl-7b-4bit`, `medgemma-4b`, `qwen2vl-2b-lora`). The full test set plus a 400-image validation subset takes roughly 2–4 h per model on one T4.
4. **nb3**: attach every nb2 output. It merges them, picks τ on validation and writes `results_test.csv`, `significance_tests.csv`, LaTeX tables and figures.
5. **nb5**: each session builds exactly the same evaluation set from fixed seeds, so sessions can run on different Kaggle accounts. Give each session its own `SESSION` letter and `MODELS_TO_RUN`. Then run the merge with all `kvqa/` outputs attached. A design fingerprint shows that every session used the same images and probes.

### Model access
MedGemma is gated. Accept its licence on Hugging Face and add a Kaggle secret named `HF_TOKEN`.

### Running outside Kaggle
The setup cell reads these environment variables:

| Variable | Meaning |
|---|---|
| `HK_INPUT` | Root that contains the dataset and earlier outputs (default `/kaggle/input`) |
| `HK_WORK` | Output directory (default `/kaggle/working`) |
| `HK_BASE` | Direct path to HyperKvasir `labeled-images/` |
| `HK_QUICK=1` | Smoke-test mode: tiny models and subsets, for checking the code only |

Main dependencies: `torch`, `timm`, `transformers` (≥ 4.56 recommended), `peft`, `bitsandbytes`, `accelerate`, `open_clip_torch`, `datasets`, `scikit-learn`, `scipy`, `pandas`, `matplotlib`.

---

## Limitations

These results are preliminary. Evaluation used image-level labels and automatic text parsing (validated on 200 hand-checked answers). It had no lesion-level annotations, no clinician assessment and no prospective testing. Lowering fabrication can raise omission, and a corrected class label does not always come with a corrected free-text description. CGR only helps when the VLM can tell a useful hint from a wrong one.

## Authors

Fahima Islam · Arafat Helal · Protik Biswas · Sinthia Siddika
Supervisor: **Prof. Dr. Dip Nandi**, Department of Computer Science, AIUB

## Citation

```bibtex
@thesis{islam2026cgr,
  title  = {Mitigating Hallucination in Vision Language Models for Gastrointestinal Endoscopy via Classifier Grounded Re-prompting},
  author = {Islam, Fahima and Helal, Arafat and Biswas, Protik and Siddika, Sinthia},
  school = {American International University-Bangladesh},
  type   = {BSc thesis},
  year   = {2026}
}
```

## Acknowledgements and data licences

- HyperKvasir: Borgli et al., *Scientific Data* 7, 283 (2020), [doi:10.1038/s41597-020-00622-y](https://doi.org/10.1038/s41597-020-00622-y), CC BY 4.0
- Kvasir-VQA: Gautam et al., *VLM4Bio '24* (ACM), [doi:10.1145/3689096.3689458](https://doi.org/10.1145/3689096.3689458), CC BY-NC 4.0
- Models: [Qwen2-VL](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct), [MedGemma](https://huggingface.co/google/medgemma-4b-it) (Health AI Developer Foundations terms), [BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224), [ConvNeXt via timm](https://github.com/huggingface/pytorch-image-models)

This is research code. It is not a medical device and must not be used for clinical decisions.
