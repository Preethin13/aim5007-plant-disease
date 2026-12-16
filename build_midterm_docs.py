# Author: Preethi Nanjunda Swamy (AIM 5007).
# An AI coding assistant drafted this file from the author's directions.
# The author specified the models, the leaf-grouped split, the ablations,
# Grad-CAM, and the PlantDoc test, and reviewed the saved metrics.
# Directions: prompts/author_directions.md.

"""Build the midterm PowerPoint and Word report from saved experiment files."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from pptx import Presentation
from pptx.dml.color import RGBColor as PptRGB
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches as PInches, Pt as PPt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
PPT_PATH = ROOT / "Midterm_Presentation_Plant_Disease.pptx"
DOC_PATH = ROOT / "Midterm_Report_Plant_Disease.docx"

TEAL = PptRGB(15, 118, 110)
TEAL_DARK = PptRGB(19, 78, 74)
INK = PptRGB(31, 41, 55)
MUTED = PptRGB(75, 85, 99)
WHITE = PptRGB(255, 255, 255)
ROW = PptRGB(240, 253, 250)


def load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def pct(value: float) -> str:
    return f"{100 * value:.2f}%"


def pct1(value: float) -> str:
    return f"{100 * value:.1f}%"


def main() -> None:
    eff_metrics = load_json(OUT / "efficientnet_b0" / "test_metrics.json")
    eff_history = load_json(OUT / "efficientnet_b0" / "history.json")
    eff_report = load_json(OUT / "efficientnet_b0" / "classification_report.json")
    confusions = load_json(OUT / "efficientnet_b0" / "top_confusions.json") or []
    resnet_history = load_json(OUT / "resnet50" / "history.json") or []
    resnet_metrics = load_json(OUT / "resnet50" / "test_metrics.json")
    baseline_metrics = load_json(OUT / "baseline" / "test_metrics.json")
    summary = load_json(OUT / "eda" / "summary.json")

    predictions = np.load(OUT / "efficientnet_b0" / "predictions.npz")
    n_test = int(summary["test"]["images"])
    n_errors = int((predictions["y_true"] != predictions["y_pred"]).sum())

    from plant_disease.models import build_model, count_parameters

    baseline_params = count_parameters(build_model("baseline", 38, pretrained=False))
    curve_path = OUT / "efficientnet_b0" / "training_curve.png"
    save_curve(eff_history, curve_path)
    gradcam = ensure_gradcam()

    build_pptx(
        eff_metrics,
        eff_history,
        confusions,
        resnet_history,
        resnet_metrics,
        baseline_metrics,
        summary,
        n_errors,
        baseline_params,
        curve_path,
        gradcam,
    )
    build_docx(
        eff_metrics,
        eff_history,
        eff_report,
        confusions,
        resnet_history,
        resnet_metrics,
        baseline_metrics,
        summary,
        n_errors,
        baseline_params,
        curve_path,
        gradcam,
    )
    print(f"wrote {PPT_PATH}")
    print(f"wrote {DOC_PATH}")


def save_curve(history: list[dict], path: Path) -> None:
    labels = []
    acc, f1 = [], []
    for row in history:
        name = "Head" if row["phase"] == "head" else f"Fine-tune {row['epoch']}"
        labels.append(name)
        acc.append(100 * row["val_accuracy"])
        f1.append(100 * row["val_macro_f1"])
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(labels))
    ax.plot(x, acc, color="#0f766e", marker="o", linewidth=2.4, label="Validation accuracy")
    ax.plot(x, f1, color="#b45309", marker="o", linewidth=2.4, label="Validation macro-F1")
    ax.set_xticks(x, labels)
    ax.set_ylim(80, 100)
    ax.set_ylabel("Score (%)")
    ax.set_title("EfficientNet-B0 on the held-out leaves")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def ensure_gradcam() -> dict | None:
    summary_path = OUT / "gradcam" / "summary.json"
    panel = OUT / "gradcam" / "panel.png"
    if summary_path.exists() and panel.exists():
        return load_json(summary_path)
    import torch
    from plant_disease.gradcam_report import run_gradcam

    torch.backends.mps.is_available = lambda: False
    try:
        return run_gradcam("efficientnet_b0")
    except Exception as exc:
        print(f"Grad-CAM skipped: {exc}")
        return load_json(summary_path)


def build_pptx(eff, history, confusions, resnet_history, resnet_metrics, baseline_metrics, summary, n_errors, baseline_params, curve_path, gradcam):
    prs = Presentation()
    prs.slide_width = PInches(13.333)
    prs.slide_height = PInches(7.5)
    blank = prs.slide_layouts[6]

    # --- title ---
    slide = prs.slides.add_slide(blank)
    panel = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, PInches(0.42), prs.slide_height)
    panel.fill.solid()
    panel.fill.fore_color.rgb = TEAL
    panel.line.fill.background()
    box = slide.shapes.add_textbox(PInches(0.85), PInches(1.7), PInches(11.5), PInches(3.4))
    tf = box.text_frame
    tf.word_wrap = True
    add_run_para(tf.paragraphs[0], "Plant disease detection from leaf images", 40, TEAL_DARK, bold=True)
    p = tf.add_paragraph()
    add_run_para(p, "Transfer learning on PlantVillage, with a first Grad-CAM check", 22, INK)
    p.space_before = PPt(16)
    p = tf.add_paragraph()
    add_run_para(p, "AIM 5007  ·  Neural Networks and Deep Learning  ·  Midterm", 18, MUTED)
    p.space_before = PPt(22)
    p = tf.add_paragraph()
    add_run_para(p, "Preethi Nanjunda Swamy", 20, INK)
    p.space_before = PPt(8)
    notes(slide, "Open with the task in one sentence: one leaf photo in, one of 38 crop-disease labels out. Say this midterm is the laboratory benchmark, and the field test is the final phase.")

    # --- problem ---
    slide = content_slide(prs, "The task, and why the dataset is not the whole story")
    bullets(
        slide,
        [
            "Input: one color photo of a single leaf. Output: one of 38 classes, a crop with a disease or a healthy leaf.",
            "Leaf symptoms are visible, and a small network can run on a phone. That is the practical case for EfficientNet-B0.",
            "PlantVillage photos were taken under controlled conditions. A high score here is a real result, and it is still a laboratory result.",
            "The final phase asks whether the same model holds up on PlantDoc field photos.",
        ],
        0.6,
        1.35,
        12.1,
        5.2,
        22,
    )
    notes(slide, "Stress the second and third bullets. The proposal’s point is that benchmark accuracy and field usefulness are different questions. Today’s number answers the benchmark.")

    # --- objectives ---
    slide = content_slide(prs, "What this midterm measures")
    bullets(
        slide,
        [
            "Target from the proposal: at least 98% test accuracy on PlantVillage, comparing a CNN trained from scratch with ResNet-50 and EfficientNet-B0.",
            "All three models are trained on the same leaf-grouped split and scored once on the same test set.",
            "EfficientNet-B0: 99.37% accuracy, 99.09% macro-F1. ResNet-50: 99.25% and 99.05%. The CNN from scratch: 89.71% and 87.70%.",
            "Both pretrained models clear 98%. The scratch network does not. That gap is the transfer-learning result.",
            "Ablations over three seeds, and the PlantDoc field test, belong to the final report.",
        ],
        0.6,
        1.35,
        12.1,
        5.4,
        20,
    )
    notes(slide, "Be explicit that you are not hiding the other models. The test set is scored once, after validation picks the checkpoint, so unfinished runs are not given a test number.")

    # --- data ---
    slide = content_slide(prs, "PlantVillage: 54,305 laboratory leaf photos, 38 classes")
    bullets(
        slide,
        [
            "14 crops. Each class is a crop–disease pair, or a healthy leaf.",
            f"Split by leaf, about 70/10/20: {summary['train']['images']:,} train, {summary['val']['images']:,} validation, {summary['test']['images']:,} test.",
            "Potato (healthy) has 152 images. Orange citrus greening has 5,507. That is a 36× gap.",
            "Accuracy alone can look strong if the model ignores rare classes. The loss is class-weighted, and macro-F1 is reported beside accuracy.",
        ],
        0.55,
        1.25,
        6.3,
        5.4,
        18,
    )
    slide.shapes.add_picture(str(OUT / "eda" / "sample_grid.png"), PInches(6.95), PInches(1.25), PInches(5.9), PInches(5.45))
    notes(slide, "Point at one diseased leaf and one healthy leaf. Then give the 152 versus 5,507 example so the weighting has a reason.")

    # --- split ---
    slide = content_slide(prs, "The split keeps every leaf on one side")
    bullets(
        slide,
        [
            "Some leaves were photographed more than once, including files whose names contain “copy.”",
            "The published train and test lists still place some of those copies on opposite sides.",
            "This project regroups by leaf id and assigns the whole leaf to train, validation, or test.",
            f"Overlap of leaves across the three splits: zero. Train leaves {summary['train']['leaves']:,}, validation {summary['val']['leaves']:,}, test {summary['test']['leaves']:,}.",
            "The checkpoint is chosen by validation macro-F1. The test set is scored once, after that choice.",
        ],
        0.6,
        1.3,
        12.1,
        5.4,
        20,
    )
    notes(slide, "This is the methodological slide. If you are asked how you avoided leakage, say leaf id, not a random image split, and say the test set never entered model selection.")

    # --- method ---
    slide = content_slide(prs, "Three models, one training recipe")
    add_table(
        slide,
        ["Model", "Initialization", "Parameters", "Role"],
        [
            ["Four-block CNN", "Random", f"{baseline_params/1e6:.2f} million", "Baseline trained from scratch"],
            ["ResNet-50", "ImageNet", "23.59 million", "Strong pretrained comparison"],
            ["EfficientNet-B0", "ImageNet", "4.06 million", "Compact model, completed run"],
        ],
        0.55,
        1.35,
        12.2,
        2.3,
    )
    bullets(
        slide,
        [
            "Transfer runs: one epoch with the trunk frozen (AdamW, learning rate 0.001), then up to three epochs of full fine-tuning at 0.0001.",
            "Shared choices: cosine decay, weight decay 0.0001, dropout 0.3, gradient clipping, class-weighted cross-entropy, early stopping on validation macro-F1.",
            "Augmentation: random crop, both flips, rotation up to 20°, mild color jitter. Color jitter stays mild because color is part of the symptom.",
            "Validation and test images are only resized and center-cropped. All models use ImageNet normalization. Seed 42.",
        ],
        0.6,
        3.85,
        12.1,
        3.0,
        16,
    )
    notes(slide, "EfficientNet is about one sixth the size of ResNet-50. That is the phone argument. Mention that vertical flip is reasonable because a leaf has no natural up.")

    # --- results ---
    slide = content_slide(prs, "Both pretrained models clear 98%. The scratch CNN does not.")
    add_table(
        slide,
        ["Model", "Test accuracy", "Test macro-F1", "Parameters"],
        [
            ["CNN from scratch", pct(baseline_metrics["test_accuracy"]), pct(baseline_metrics["test_macro_f1"]), "0.40 million"],
            ["ResNet-50", pct(resnet_metrics["test_accuracy"]), pct(resnet_metrics["test_macro_f1"]), "23.59 million"],
            ["EfficientNet-B0", pct(eff["test_accuracy"]), pct(eff["test_macro_f1"]), "4.06 million"],
        ],
        0.45,
        1.25,
        7.5,
        2.15,
    )
    bullets(
        slide,
        [
            f"Same {summary['test']['images']:,} test images for every model. EfficientNet-B0 misses {n_errors}.",
            "EfficientNet-B0 matches ResNet-50 and uses about one sixth of the parameters.",
            "Macro-F1 stays close to accuracy for the pretrained models, so the large classes are not carrying the score alone.",
            "The scratch CNN was still improving at epoch 6. It remains about 10 points behind after the scheduled run.",
        ],
        8.15,
        1.3,
        4.7,
        3.3,
        16,
    )
    slide.shapes.add_picture(str(OUT / "comparison.png"), PInches(0.55), PInches(3.55), PInches(7.2), PInches(3.35))
    notes(slide, "Read the test row slowly. Then say the frozen trunk alone was already at 91% validation accuracy, which is the transfer-learning result before any fine-tuning.")

    # --- curve ---
    slide = content_slide(prs, "Fine-tuning is what pushes the model past 98%")
    slide.shapes.add_picture(str(curve_path), PInches(0.5), PInches(1.35), PInches(7.3), PInches(5.3))
    bullets(
        slide,
        [
            "Frozen trunk, one epoch: validation macro-F1 88.6%.",
            "After the first fine-tune epoch: 97.9%.",
            "After the third: 99.2%.",
            "The gain from epoch 2 to epoch 3 is 0.25 points. The run was near a plateau and still improving on every epoch, so early stopping did not fire.",
        ],
        7.9,
        1.6,
        4.9,
        4.8,
        18,
    )
    notes(slide, "Walk left to right on the chart. The jump is between the frozen head and the first fine-tune epoch. Later epochs are smaller gains.")

    # --- errors ---
    slide = content_slide(prs, "The mistakes stay inside the same crop")
    slide.shapes.add_picture(
        str(OUT / "efficientnet_b0" / "confusions.png"),
        PInches(0.4),
        PInches(1.25),
        PInches(7.5),
        PInches(5.5),
    )
    bullets(
        slide,
        [
            "Weakest class: corn gray leaf spot, F1 90.6% on 103 test images. Most of those errors are northern leaf blight, and the reverse error also happens.",
            "Tomato early blight, late blight, target spot, and septoria form the other cluster.",
            "Those pairs share a crop and a spot-like symptom. The model is not confusing corn with tomato.",
            "Potato (healthy) has the smallest class in the dataset and still reaches F1 98.4% on 32 test images.",
        ],
        8.0,
        1.4,
        4.9,
        5.3,
        16,
    )
    notes(slide, "The corn pair is the one to remember. Gray leaf spot and northern leaf blight look similar, and the errors run in both directions.")

    # --- gradcam ---
    slide = content_slide(prs, "Grad-CAM: the explanation sits on the leaf")
    if gradcam and (OUT / "gradcam" / "panel.png").exists():
        slide.shapes.add_picture(str(OUT / "gradcam" / "panel.png"), PInches(0.35), PInches(1.2), PInches(7.6), PInches(5.6))
        attention = f"{100 * gradcam['mean_leaf_attention']:.0f}%"
        extra = [
            f"Mean leaf attention on these examples: {attention}.",
            "Leaf attention is the share of the heatmap that is not the plain backdrop.",
            "A high value means the explanation is on the leaf. It does not prove the model is using the lesion rather than leaf shape.",
            "Laboratory backgrounds make this an easy version of the test. Field photos are the harder one.",
        ]
    else:
        extra = [
            "Grad-CAM reads the last convolutional layer and highlights pixels that raised the predicted class score.",
            "Leaf attention measures how much of that map falls off the plain backdrop.",
            "The figure is saved by python -m plant_disease.gradcam_report.",
        ]
    bullets(slide, extra, 8.1, 1.45, 4.8, 5.2, 16)
    notes(slide, "Define Grad-CAM in one sentence, then the limitation in the next. Do not claim the heatmap proves the model sees the disease spot.")

    # --- next ---
    slide = content_slide(prs, "What the final report still has to answer")
    bullets(
        slide,
        [
            "Repeat the three-model comparison at two more seeds. This report is seed 42 only.",
            "Ablations at those seeds: pretraining, frozen trunk versus full fine-tuning, augmentation, training-set size, and weighted loss versus ordinary loss.",
            "PlantDoc as an external test. The question is how far laboratory accuracy drops on field photos, and whether stronger augmentation shrinks that gap.",
            "The training entry point already accepts --from-scratch, --no-augment, and --no-class-weights.",
        ],
        0.6,
        1.4,
        12.1,
        4.6,
        22,
    )
    notes(slide, "Close on PlantDoc. The midterm shows the model can solve the lab dataset. The final report asks whether that solution survives a real photograph.")

    # --- references ---
    slide = content_slide(prs, "References")
    bullets(
        slide,
        [
            "He, K., Zhang, X., Ren, S., and Sun, J. (2016). Deep residual learning for image recognition. CVPR.",
            "Mohanty, S. P., Hughes, D. P., and Salathé, M. (2016). Using deep learning for image-based plant disease detection. Frontiers in Plant Science, 7, 1419.",
            "Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. ICCV.",
            "Singh, D., et al. (2020). PlantDoc: A dataset for visual plant disease detection. CoDS-COMAD.",
            "Tan, M., and Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. ICML.",
        ],
        0.6,
        1.4,
        12.1,
        5.2,
        18,
    )
    notes(slide, "You only need Mohanty if someone asks where the data come from, and Selvaraju if someone asks what Grad-CAM is.")

    prs.save(PPT_PATH)


def resnet_status_line(history, metrics) -> str:
    if metrics:
        return (
            f"ResNet-50 test accuracy {pct(metrics['test_accuracy'])}, "
            f"macro-F1 {pct(metrics['test_macro_f1'])}."
        )
    if history:
        row = history[-1]
        if row["phase"] == "head":
            return (
                "ResNet-50 so far, validation only, frozen trunk: "
                f"accuracy {pct1(row['val_accuracy'])}, macro-F1 {pct1(row['val_macro_f1'])}."
            )
        return (
            "ResNet-50 validation after the latest finished epoch: "
            f"accuracy {pct1(row['val_accuracy'])}, macro-F1 {pct1(row['val_macro_f1'])}."
        )
    return "ResNet-50 uses the same recipe and has not written a score yet."


def baseline_status_line(metrics) -> str:
    if metrics:
        return (
            f"CNN from scratch, test accuracy {pct(metrics['test_accuracy'])}, "
            f"macro-F1 {pct(metrics['test_macro_f1'])}."
        )
    return "The from-scratch CNN is the remaining run on this split. Its test number is not filled in early."


def content_slide(prs, title: str):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, PInches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = TEAL
    bar.line.fill.background()
    box = slide.shapes.add_textbox(PInches(0.5), PInches(0.22), PInches(12.3), PInches(0.7))
    add_run_para(box.text_frame.paragraphs[0], title, 28, TEAL_DARK, bold=True)
    foot = slide.shapes.add_textbox(PInches(0.5), PInches(7.15), PInches(12.3), PInches(0.28))
    add_run_para(
        foot.text_frame.paragraphs[0],
        "AIM 5007   ·   Plant disease detection   ·   Preethi Nanjunda Swamy",
        12,
        MUTED,
    )
    return slide


def add_run_para(paragraph, text, size, color, bold=False):
    paragraph.clear()
    paragraph.alignment = PP_ALIGN.LEFT
    run = paragraph.add_run()
    run.text = text
    run.font.size = PPt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = "Calibri"
    paragraph.font.size = PPt(size)
    paragraph.font.name = "Calibri"


def bullets(slide, items, left, top, width, height, size):
    box = slide.shapes.add_textbox(PInches(left), PInches(top), PInches(width), PInches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        paragraph = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        add_run_para(paragraph, "•  " + item, size, INK)
        paragraph.space_after = PPt(8)
        paragraph.level = 0
    return box


def notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def add_table(slide, headers, rows, left, top, width, height):
    table_shape = slide.shapes.add_table(len(rows) + 1, len(headers), PInches(left), PInches(top), PInches(width), PInches(height))
    table = table_shape.table
    for j, header in enumerate(headers):
        cell = table.cell(0, j)
        cell.text = header
        shade(cell, TEAL)
        for paragraph in cell.text_frame.paragraphs:
            paragraph.font.bold = True
            paragraph.font.size = PPt(13)
            paragraph.font.color.rgb = WHITE
            paragraph.font.name = "Calibri"
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = table.cell(i + 1, j)
            cell.text = value
            if i % 2 == 0:
                shade(cell, ROW)
            for paragraph in cell.text_frame.paragraphs:
                paragraph.font.size = PPt(13)
                paragraph.font.color.rgb = INK
                paragraph.font.name = "Calibri"
                paragraph.font.bold = j == 0
    return table


def shade(cell, color):
    cell.fill.solid()
    cell.fill.fore_color.rgb = color


def build_docx(eff, history, report, confusions, resnet_history, resnet_metrics, baseline_metrics, summary, n_errors, baseline_params, curve_path, gradcam):
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)
    style.font.color.rgb = RGBColor(31, 41, 55)
    for section in doc.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Plant Disease Detection from Leaf Images")
    run.bold = True
    run.font.size = Pt(22)
    run.font.color.rgb = RGBColor(19, 78, 74)
    run.font.name = "Calibri"
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = sub.add_run("Transfer learning and Grad-CAM")
    r.italic = True
    r.font.size = Pt(14)
    r.font.name = "Calibri"
    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    m = meta.add_run(
        "Midterm report\nAIM 5007, Neural Networks and Deep Learning\nPreethi Nanjunda Swamy\nNovember 1, 2026"
    )
    m.font.size = Pt(12)
    m.font.name = "Calibri"

    doc.add_heading("Abstract", level=1)
    doc.add_paragraph(
        "This report compares three leaf-disease classifiers on the PlantVillage color dataset: "
        "54,305 images in 38 classes. Photos that belong to the same physical leaf are kept inside one split, "
        "and the test images are not used to choose a checkpoint. A four-block CNN trained from scratch is compared "
        "with ImageNet ResNet-50 and EfficientNet-B0. The pretrained models are trained first with a frozen trunk "
        "and then fine-tuned with AdamW, a cosine learning-rate schedule, and a class-weighted loss. "
        f"On 10,938 held-out test images, EfficientNet-B0 reaches {pct(eff['test_accuracy'])} accuracy and "
        f"{pct(eff['test_macro_f1'])} macro-F1. ResNet-50 reaches {pct(resnet_metrics['test_accuracy'])} and "
        f"{pct(resnet_metrics['test_macro_f1'])}. The scratch CNN reaches {pct(baseline_metrics['test_accuracy'])} and "
        f"{pct(baseline_metrics['test_macro_f1'])}. Both pretrained models clear the 98% target. "
        "The scratch network does not. The remaining errors of the best model are mostly between diseases of the same crop. "
        "Grad-CAM checks whether the explanation falls on the leaf rather than on the plain laboratory background. "
        "Three-seed ablations and the PlantDoc field test are the remaining parts of the project."
    )

    doc.add_heading("1. Introduction", level=1)
    doc.add_paragraph(
        "Plant diseases reduce yield, and many of them can be recognized from spots, mold, or a change in leaf color. "
        "A farmer with a phone camera and a small neural network could, in principle, get a first diagnosis without waiting for an expert. "
        "Convolutional networks already do well on this kind of photograph when the photograph is taken in controlled conditions "
        "(Mohanty, Hughes, and Salathé, 2016). The difficulty the proposal is built around is the next one: a model that is accurate "
        "on a laboratory benchmark can still fail on a picture taken in a field."
    )
    doc.add_paragraph(
        "This midterm report covers the laboratory benchmark. The field-photo test, using PlantDoc (Singh et al., 2020), "
        "is left for the final report, along with the ablation studies. The goal here is to show a careful split, a from-scratch baseline "
        "and two pretrained models under one recipe, and a first look at what the best finished model is using when it makes a prediction."
    )

    doc.add_heading("2. Objectives covered here", level=1)
    doc.add_paragraph(
        "The proposal sets four objectives. This report completes the first and starts the third."
    )
    doc.add_paragraph(
        "O1. Compare a four-block CNN trained from scratch with ImageNet ResNet-50 and EfficientNet-B0, with a target of at least 98% test accuracy. "
        f"EfficientNet-B0 reaches {pct(eff['test_accuracy'])}. ResNet-50 reaches {pct(resnet_metrics['test_accuracy'])}. "
        f"The scratch CNN reaches {pct(baseline_metrics['test_accuracy'])}.",
        style="List Number",
    )
    doc.add_paragraph(
        "O2. Ablations on pretraining, fine-tuning depth, augmentation, training-set size, and class-imbalance handling, averaged over three seeds. "
        "Those runs are the final phase. The training script already has switches for training from scratch, turning augmentation off, and turning class weights off.",
        style="List Number",
    )
    doc.add_paragraph(
        "O3. Use Grad-CAM to see whether a prediction depends on the leaf or on the background. A first set of maps is included in Section 7.",
        style="List Number",
    )
    doc.add_paragraph(
        "O4. Measure the drop from laboratory images to field images, and test whether stronger augmentation reduces it. That experiment needs PlantDoc and is not in this report.",
        style="List Number",
    )

    doc.add_heading("3. Dataset", level=1)
    doc.add_paragraph(
        "The images are the color subset of PlantVillage (Mohanty et al., 2016), 54,305 RGB photographs in 38 folders. "
        "Each folder is one class: a crop together with a disease, or a healthy leaf of that crop. There are 14 crops. "
        "The class names and the zero-based order follow the public release, so the label for a folder does not depend on alphabetical sorting."
    )
    doc.add_paragraph(
        "The classes are far from balanced. Potato (healthy) contains 152 images. Orange Huanglongbing, stored under the dataset spelling "
        "Haunglongbing (citrus greening), contains 5,507. The largest class is about 36 times the smallest. "
        "A model can score well on accuracy by favoring the large classes. Two design choices follow from that fact. "
        "The training loss weights each class by the inverse of its frequency, using balanced weights, and every result is reported as accuracy and as macro-F1. "
        "Macro-F1 gives each class the same weight in the average."
    )
    add_picture(doc, OUT / "eda" / "sample_grid.png", 6.4)
    caption(doc, "Figure 1. Twelve PlantVillage classes. Symptoms are usually large and the background is plain.")
    add_picture(doc, OUT / "eda" / "class_balance.png", 5.6)
    caption(doc, "Figure 2. Image counts for all 38 classes. A few classes, mostly tomato diseases and citrus greening, dominate the collection.")

    doc.add_heading("4. A split that does not leak leaves", level=1)
    doc.add_paragraph(
        "PlantVillage contains more than one photo of some leaves. The file names often mark the extras with the word “copy.” "
        "If those photos are split at random, a model can be tested on a second view of a leaf it has already trained on. "
        "The published color train and test lists were checked against a leaf id derived from the file name and the PlantVillage leaf map. "
        "A few hundred copy-pairs still sit on opposite sides of that published cut."
    )
    doc.add_paragraph(
        "The split used here is rebuilt from the leaf id. Within each class, whole leaves are assigned to train, validation, or test "
        "until the image counts are near 70%, 10%, and 20%. The random seed is 42. "
        f"The resulting sizes are {summary['train']['images']:,} training images "
        f"({summary['train']['leaves']:,} leaves), {summary['val']['images']:,} validation images "
        f"({summary['val']['leaves']:,} leaves), and {summary['test']['images']:,} test images "
        f"({summary['test']['leaves']:,} leaves). Every class appears in every split. "
        "No leaf id appears in more than one split."
    )
    doc.add_paragraph(
        "Model selection uses validation macro-F1 only. The test set is scored after the checkpoint has been chosen, and it is scored once. "
        "That is why an unfinished run is not given a test number in this report."
    )

    doc.add_heading("5. Models", level=1)
    doc.add_paragraph(
        "The baseline is a four-block convolutional network trained from random initialization. "
        "Each block is a 3×3 convolution, batch normalization, a ReLU, and 2×2 max-pooling. "
        "The four widths are 32, 64, 128, and 256. Global average pooling, dropout with probability 0.3, and a linear layer produce the 38 logits. "
        f"The network has {baseline_params:,} parameters. It is small on purpose: it is the model that has to learn leaf features from this dataset alone."
    )
    doc.add_paragraph(
        "ResNet-50 (He et al., 2016) starts from ImageNet weights. The original classification layer is replaced by dropout and a linear layer of 38 outputs. "
        "The network has 23,585,894 parameters. EfficientNet-B0 (Tan and Le, 2019) is set up the same way and has 4,056,226 parameters, "
        "about one sixth of ResNet-50. EfficientNet-B0 is the model that could realistically run on a phone, which is the deployment setting in the proposal."
    )
    doc.add_paragraph(
        "For both pretrained models the first epoch trains only the new classifier. The trunk is frozen. "
        "The best classifier weights are reloaded, the trunk is unfrozen, and the whole network is fine-tuned at a lower learning rate. "
        "The from-scratch CNN has no frozen stage. It is trained end to end."
    )

    doc.add_heading("6. Training", level=1)
    doc.add_paragraph(
        "The optimizer is AdamW. Weight decay is 0.0001. The learning rate follows a cosine schedule within each phase. "
        "The frozen-head phase uses learning rate 0.001 for one epoch. Fine-tuning uses learning rate 0.0001 for up to three epochs. "
        "The baseline uses learning rate 0.001 for up to six epochs. Gradients are clipped at global norm 1. "
        "Early stopping watches validation macro-F1, with patience of two epochs during fine-tuning and four during baseline training. "
        "On the finished EfficientNet run the validation score improved at every epoch, so early stopping did not end the run."
    )
    doc.add_paragraph(
        "The loss is class-weighted cross-entropy. The weight of a class is the number of training images divided by the number of classes present times the number of images in that class. "
        "On this training split the weights range from 0.26 to 9.58. The rare classes, including healthy potato, are upweighted."
    )
    doc.add_paragraph(
        "Training augmentation is a random resized crop covering 70% to 100% of the image, a horizontal flip, a vertical flip, a rotation of up to 20 degrees, "
        "and color jitter of 0.2 on brightness, contrast, and saturation, with hue jitter of only 0.02. "
        "A leaf has no natural upright direction, so the vertical flip is reasonable. Hue jitter is kept small because a shift in color can imitate, or hide, a symptom. "
        "Validation and test images are resized and center-cropped, with no random augmentation. "
        "Every model is normalized with the ImageNet mean and standard deviation, so the pretrained trunks receive the input scale they were trained on. "
        "Images are 224×224. The batch size is 32 for the pretrained models. The random seed is 42. "
        "The final report will repeat the comparison at two more seeds."
    )

    doc.add_heading("7. Results", level=1)
    doc.add_paragraph(
        "Table 1 is the EfficientNet-B0 run. The frozen trunk, after a single epoch of classifier training, already reaches 91.06% validation accuracy and 88.62% validation macro-F1. "
        "ImageNet features carry a large part of this laboratory task before any leaf-specific fine-tuning. "
        "Full fine-tuning then moves validation macro-F1 from 88.62% to 97.91%, 98.94%, and 99.19% across three epochs. "
        "The selected checkpoint is the third fine-tuning epoch. On the test set, which was not used to make that choice, "
        f"accuracy is {pct(eff['test_accuracy'])} and macro-F1 is {pct(eff['test_macro_f1'])}. "
        f"Weighted F1 is {pct(eff['test_weighted_f1'])}. "
        f"Of {summary['test']['images']:,} test images, {n_errors} are misclassified."
    )
    doc.add_paragraph(
        "Test macro-F1 and the validation macro-F1 of the chosen checkpoint differ by about 0.1 percentage points "
        f"({pct(eff['test_macro_f1'])} versus {pct(eff['best_val_macro_f1'])}). "
        "The validation leaves were a fair stand-in for the test leaves on this run. "
        "The gain from the second fine-tuning epoch to the third is about 0.25 points of validation macro-F1. "
        "The model was close to a plateau and had not stopped improving."
    )

    table = doc.add_table(rows=1, cols=4)
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for cell, text in zip(hdr, ["Stage", "Train accuracy", "Validation accuracy", "Validation macro-F1"]):
        cell.text = text
    stage_rows = []
    for row in history:
        stage = "Frozen trunk, epoch 1" if row["phase"] == "head" else f"Fine-tune, epoch {row['epoch']}"
        stage_rows.append(
            [stage, pct(row["train_accuracy"]), pct(row["val_accuracy"]), pct(row["val_macro_f1"])]
        )
    for values in stage_rows:
        cells = table.add_row().cells
        for cell, value in zip(cells, values):
            cell.text = value
    caption(doc, "Table 1. EfficientNet-B0 training stages. The test set is not in this table; it is scored only at the end.")
    doc.add_paragraph(
        f"Test result for the selected checkpoint: accuracy {pct(eff['test_accuracy'])}, "
        f"macro-F1 {pct(eff['test_macro_f1'])}, on {summary['test']['images']:,} images."
    )
    add_picture(doc, curve_path, 6.2)
    caption(doc, "Figure 3. Validation accuracy and macro-F1 for EfficientNet-B0. The first point is the frozen trunk. The later points are fine-tuning.")

    doc.add_paragraph(
        "Table 2 puts the three test scores side by side. The checkpoint for each model was chosen on validation macro-F1, and the test set was scored once. "
        f"ResNet-50 reaches {pct(resnet_metrics['test_accuracy'])} accuracy and {pct(resnet_metrics['test_macro_f1'])} macro-F1, "
        f"with a best validation macro-F1 of {pct(resnet_metrics['best_val_macro_f1'])} at fine-tuning epoch {resnet_metrics['best_epoch']}. "
        f"The four-block CNN reaches {pct(baseline_metrics['test_accuracy'])} accuracy and {pct(baseline_metrics['test_macro_f1'])} macro-F1 "
        f"after {baseline_metrics['best_epoch']} epochs. Its validation macro-F1 was still rising at the last epoch "
        "(from 58.0% after epoch 1 to 87.8% after epoch 6), so a longer run could narrow the gap. "
        "Under this schedule the gap is about ten points of accuracy, and it is the evidence that ImageNet initialization matters on this dataset. "
        "EfficientNet-B0 matches ResNet-50 with 4.06 million parameters instead of 23.59 million."
    )
    comparison = doc.add_table(rows=1, cols=4)
    comparison.style = "Table Grid"
    for cell, text in zip(comparison.rows[0].cells, ["Model", "Test accuracy", "Test macro-F1", "Parameters"]):
        cell.text = text
    for values in [
        ["CNN from scratch", pct(baseline_metrics["test_accuracy"]), pct(baseline_metrics["test_macro_f1"]), f"{baseline_params:,}"],
        ["ResNet-50", pct(resnet_metrics["test_accuracy"]), pct(resnet_metrics["test_macro_f1"]), f"{resnet_metrics['parameters']:,}"],
        ["EfficientNet-B0", pct(eff["test_accuracy"]), pct(eff["test_macro_f1"]), f"{eff['parameters']:,}"],
    ]:
        cells = comparison.add_row().cells
        for cell, value in zip(cells, values):
            cell.text = value
    caption(doc, "Table 2. Test scores after validation model selection. One seed (42). The same 10,938 images are used for every row.")
    if (OUT / "comparison.png").exists():
        add_picture(doc, OUT / "comparison.png", 6.2)
        caption(doc, "Figure 4. Test accuracy and macro-F1 for the three models.")
    if (OUT / "training_curves.png").exists():
        add_picture(doc, OUT / "training_curves.png", 6.4)
        caption(doc, "Figure 5. Validation loss and macro-F1. The dashed line marks the start of fine-tuning for the pretrained models. The scratch CNN trains for six epochs and is still climbing.")

    doc.add_heading("8. Error analysis", level=1)
    doc.add_paragraph(
        f"With {n_errors} errors in {summary['test']['images']:,} images, the interesting question is which classes those errors come from. "
        "The weakest test class is corn gray leaf spot (Cercospora / gray leaf spot), with F1 90.6%, precision corresponding to that class in the report, "
        "and recall 89.3% on 103 test images. The next weakest is corn northern leaf blight, F1 94.8% on 199 test images. "
        "Eleven gray-leaf-spot images are predicted as northern leaf blight, and eight northern-leaf-blight images are predicted as gray leaf spot. "
        "The two diseases produce elongated lesions on the same crop, and the errors run in both directions."
    )
    doc.add_paragraph(
        "The other repeated confusions are inside tomato: leaf mold predicted as target spot (5), target spot predicted as septoria (4), "
        "spider mites predicted as target spot (4), and early blight predicted as late blight (4). "
        "Grape esca is predicted as grape black rot three times. "
        "In the top eight confusion pairs, the true class and the predicted class are always the same crop. "
        "The model is mixing similar symptoms, which is a different failure from mixing unrelated plants."
    )
    doc.add_paragraph(
        "The class-weighting choice can be checked on the smallest class. Potato (healthy) has 32 images in this test split and an F1 of 98.4%. "
        "A high overall accuracy is therefore not only a story about citrus greening and the large tomato classes. "
        "Several classes, including apple black rot, apple cedar rust, and blueberry (healthy), have perfect test F1 on this seed."
    )
    add_picture(doc, OUT / "efficientnet_b0" / "confusions.png", 6.3)
    caption(doc, "Figure 6. The most common test confusions of EfficientNet-B0. Counts are images, not percentages. The largest bar is 11 images.")

    doc.add_heading("9. Grad-CAM", level=1)
    doc.add_paragraph(
        "Accuracy does not say which pixels the network used. Grad-CAM (Selvaraju et al., 2017) builds a heatmap from the last convolutional layer. "
        "Each feature map is weighted by the average gradient of the predicted class, the weighted maps are summed, and negative values are set to zero. "
        "Bright regions are pixels that increased the score of the class the model predicted. "
        "For EfficientNet-B0 the target layer is the last convolution in the feature trunk, the 1×1 projection to 1,280 channels."
    )
    doc.add_paragraph(
        "On a PlantVillage photo the background is usually a plain gray or black surface. "
        "Leaf attention is defined here as the share of the Grad-CAM mass that does not match the color of the image border. "
        "It is a check that the explanation sits on the leaf, under the assumption that the border is background. "
        "It is not a proof that the model is using the lesion rather than the overall shape or color of the leaf."
    )
    if gradcam and (OUT / "gradcam" / "panel.png").exists():
        add_picture(doc, OUT / "gradcam" / "panel.png", 6.4)
        caption(
            doc,
            "Figure 7. Grad-CAM for EfficientNet-B0 on held-out test images. Each row is the input, the heatmap, and the overlay. "
            f"Mean leaf attention on these examples is {100 * gradcam['mean_leaf_attention']:.0f}%.",
        )
        doc.add_paragraph(gradcam.get("reading", ""))
    else:
        doc.add_paragraph(
            "The Grad-CAM panel is produced by python -m plant_disease.gradcam_report after the checkpoint is saved. "
            "The reading of that panel is the same one given above: a map on the leaf supports the claim that the network is not relying on the empty background, "
            "and a laboratory background makes that claim easier than a field background would."
        )

    doc.add_heading("10. Discussion", level=1)
    doc.add_paragraph(
        "The scratch CNN at 89.71% accuracy shows what this dataset yields without ImageNet features. "
        "ResNet-50 and EfficientNet-B0 both sit just above 99.2%, so the extra 19 million parameters in ResNet-50 do not buy a higher score here. "
        "EfficientNet-B0 is the model to keep: it meets the accuracy target and it is the smaller network. "
        "Two further results matter. The first is that a frozen ImageNet trunk, with a new classifier trained for one epoch, "
        "already reaches about 91% validation accuracy. Fine-tuning is responsible for the rest of the climb to 99%. "
        "The second is that macro-F1 stays close to accuracy on a dataset whose largest class is 36 times the smallest. "
        "The class-weighted loss and the macro-F1 metric were there to catch a model that only learned the common classes. On this seed, that failure did not happen."
    )
    doc.add_paragraph(
        "The number should still be read as a laboratory number. The photographs are centered leaves on simple backgrounds, and many symptoms fill a large part of the leaf. "
        "A model can be right for reasons that will not survive a cluttered field photo: leaf shape, the uniform background, or the particular lighting of the capture rig. "
        "Grad-CAM on these images can rule out the most obvious version of the background shortcut. It cannot rule out the field-photo failure. That is the PlantDoc experiment."
    )
    doc.add_paragraph(
        "The corn gray-leaf-spot result is the clearest limit inside the laboratory data. Even at 99.4% accuracy, two visually similar corn diseases remain the main source of errors. "
        "A final-report error analysis should look at those images directly and ask whether a human labeler would make the same swap."
    )

    doc.add_heading("11. Work remaining for the final report", level=1)
    doc.add_paragraph(
        "The three-model comparison in this report uses one seed. The final report repeats it at two more seeds so the gap between the scratch CNN and the pretrained models is not a single-run accident. "
        "The scratch CNN was still improving at epoch 6, so one of those repeats can also give it a longer schedule."
    )
    doc.add_paragraph(
        "The ablation plan is unchanged from the proposal. Each cell is repeated at three seeds: with and without ImageNet initialization, "
        "frozen trunk versus full fine-tuning, augmentation on and off, smaller training sets, and weighted loss versus ordinary cross-entropy. "
        "The quantity to watch is macro-F1, especially on the rare classes, rather than accuracy alone."
    )
    doc.add_paragraph(
        "PlantDoc is the external test. The model trained here will be evaluated on field images without further training, "
        "and a second time after training with stronger augmentation, to see whether the laboratory-to-field gap shrinks. "
        "That result is the one that speaks to the phone-based diagnosis story. The 99.4% figure in this report does not."
    )

    doc.add_heading("References", level=1)
    for text in [
        "He, K., Zhang, X., Ren, S., and Sun, J. (2016). Deep residual learning for image recognition. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR).",
        "Mohanty, S. P., Hughes, D. P., and Salathé, M. (2016). Using deep learning for image-based plant disease detection. Frontiers in Plant Science, 7, 1419.",
        "Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., and Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. In Proceedings of the IEEE International Conference on Computer Vision (ICCV).",
        "Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., and Batra, N. (2020). PlantDoc: A dataset for visual plant disease detection. In Proceedings of the 7th ACM IKDD CoDS and 25th COMAD.",
        "Tan, M., and Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. In Proceedings of the 36th International Conference on Machine Learning (ICML).",
    ]:
        p = doc.add_paragraph(text)
        p.paragraph_format.space_after = Pt(8)
        p.paragraph_format.left_indent = Inches(0.25)

    doc.save(DOC_PATH)


def status_paragraph(resnet_history, resnet_metrics, baseline_metrics, baseline_params) -> str:
    parts = []
    if resnet_metrics:
        parts.append(
            f"ResNet-50, evaluated once on the test set after validation model selection, "
            f"reaches accuracy {pct(resnet_metrics['test_accuracy'])} and macro-F1 {pct(resnet_metrics['test_macro_f1'])}."
        )
    elif resnet_history:
        row = resnet_history[-1]
        if row["phase"] == "head":
            parts.append(
                "ResNet-50 has completed only the frozen-backbone stage on this split. "
                f"Validation accuracy is {pct(row['val_accuracy'])} and validation macro-F1 is {pct(row['val_macro_f1'])}, "
                "close to the frozen-trunk result for EfficientNet-B0 (91.06% and 88.62%). "
                "That number is a validation number. The test set will be scored after fine-tuning selects a checkpoint."
            )
        else:
            parts.append(
                "ResNet-50 fine-tuning is underway. The latest finished validation epoch has "
                f"accuracy {pct(row['val_accuracy'])} and macro-F1 {pct(row['val_macro_f1'])}. "
                "The test set has not been scored for this model."
            )
    if baseline_metrics:
        parts.append(
            f"The four-block CNN, trained from scratch, reaches test accuracy {pct(baseline_metrics['test_accuracy'])} "
            f"and macro-F1 {pct(baseline_metrics['test_macro_f1'])}."
        )
    else:
        parts.append(
            f"The four-block CNN ({baseline_params:,} parameters, trained from scratch) is the remaining model on this split. "
            "It will be scored on the test set only after its validation checkpoint is chosen."
        )
    return " ".join(parts)


def add_picture(doc, path: Path, width: float) -> None:
    if path.exists():
        doc.add_picture(str(path), width=Inches(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER


def caption(doc, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.italic = True
    run.font.size = Pt(10)
    run.font.name = "Calibri"
    run.font.color.rgb = RGBColor(75, 85, 99)


if __name__ == "__main__":
    main()
