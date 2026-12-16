# Author: Preethi Nanjunda Swamy (AIM 5007).
# An AI coding assistant drafted this file from the author's directions.
# The author specified the models, the leaf-grouped split, the ablations,
# Grad-CAM, and the PlantDoc test, and reviewed the saved metrics.
# Directions: prompts/author_directions.md.

"""Mid-stage slides: problem, data and models, preliminary results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
PPT_PATH = ROOT / "Midstage_Presentation_Plant_Disease.pptx"

NAVY = RGBColor(27, 42, 65)
INK = RGBColor(33, 37, 41)
MUTED = RGBColor(90, 98, 104)
WHITE = RGBColor(255, 255, 255)
ROW = RGBColor(244, 246, 248)
LINE = RGBColor(210, 214, 218)


def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def load(name: str) -> dict:
    return json.loads((OUT / name).read_text())


def main() -> None:
    summary = load("eda/summary.json")
    eff = load("efficientnet_b0/test_metrics.json")
    resnet = load("resnet50/test_metrics.json")
    baseline = load("baseline/test_metrics.json")
    history = load("efficientnet_b0/history.json")
    predictions = np.load(OUT / "efficientnet_b0" / "predictions.npz")
    n_errors = int((predictions["y_true"] != predictions["y_pred"]).sum())
    head = history[0]
    final_val = history[-1]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    prs.core_properties.title = "Mid-stage presentation: plant disease classification"
    prs.core_properties.author = "Preethi Nanjunda Swamy"

    title_slide(prs)
    problem_slide(prs)
    dataset_slide(prs, summary)
    method_slide(prs)
    models_slide(prs)
    results_slide(prs, summary, eff, resnet, baseline, n_errors)
    training_slide(prs, head, final_val)
    errors_slide(prs)
    prs.save(PPT_PATH)
    print(PPT_PATH)


def title_slide(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(2.15), Inches(2.2), Inches(0.045))
    rule.fill.solid()
    rule.fill.fore_color.rgb = NAVY
    rule.line.fill.background()
    box = slide.shapes.add_textbox(Inches(0.8), Inches(2.4), Inches(11.5), Inches(3.2))
    frame = box.text_frame
    frame.word_wrap = True
    write(frame.paragraphs[0], "Mid-stage presentation", 18, MUTED)
    paragraph = frame.add_paragraph()
    write(paragraph, "Plant disease classification from leaf images", 34, NAVY, bold=True)
    paragraph.space_before = Pt(8)
    paragraph = frame.add_paragraph()
    write(paragraph, "AIM 5007  ·  Neural Networks and Deep Learning", 18, INK)
    paragraph.space_before = Pt(18)
    paragraph = frame.add_paragraph()
    write(paragraph, "Preethi Nanjunda Swamy", 18, INK)
    paragraph.space_before = Pt(4)
    notes(
        slide,
        "Good morning. This is my mid-stage presentation on plant disease classification from leaf images. "
        "I will cover three parts: the problem, the dataset and models, and the results so far.",
    )


def problem_slide(prs: Presentation) -> None:
    slide = content(prs, "1.  Problem description")
    bullets(
        slide,
        [
            "The task is to assign one leaf photograph to one of 38 classes: a crop–disease pair, or a healthy leaf.",
            "Foliar diseases often produce visible symptoms, so a photograph is a suitable input for classification.",
            "Convolutional networks reach high accuracy on laboratory images, but accuracy falls on field photographs (Mohanty et al., 2016).",
            "This stage measures laboratory performance. Evaluation on field images (PlantDoc) is left for the final stage.",
            "The target is test accuracy of at least 98%, reported together with macro-F1 because class sizes are unequal.",
        ],
        0.7,
        1.55,
        11.9,
        5.2,
        22,
    )
    notes(
        slide,
        "The task is to take one photograph of a leaf and assign it to one of 38 classes. "
        "Each class is a crop with a disease, or a healthy leaf of that crop. "
        "Earlier work shows that convolutional networks are accurate on laboratory photos, and less accurate on photos taken in the field. "
        "This stage uses laboratory images only. Field images, from PlantDoc, are for the final stage. "
        "The target I set is at least 98 percent test accuracy. I also report macro-F1, because some classes are much larger than others.",
    )


def dataset_slide(prs: Presentation, summary: dict) -> None:
    slide = content(prs, "2.  Dataset")
    bullets(
        slide,
        [
            "Source: PlantVillage color subset, 54,305 images, 38 classes, and 14 crops.",
            f"Split by leaf, approximately 70/10/20: {summary['train']['images']:,} training, {summary['val']['images']:,} validation, and {summary['test']['images']:,} test images.",
            "Repeated photographs of the same leaf remain in one split, so they cannot appear in both training and test.",
            "Class size ranges from 152 images (potato, healthy) to 5,507 (citrus greening). The loss is weighted by class frequency.",
        ],
        0.55,
        1.4,
        6.3,
        5.2,
        18,
    )
    slide.shapes.add_picture(str(OUT / "eda" / "sample_grid.png"), Inches(7.05), Inches(1.45), Inches(5.7), Inches(5.3))
    notes(
        slide,
        "The data are the PlantVillage color images: 54,305 photographs, 38 classes, and 14 crops. "
        "I split the images by leaf, about 70 percent training, 10 percent validation, and 20 percent test. "
        "That gives 37,853 training images, 5,514 validation images, and 10,938 test images. "
        "Some leaves were photographed more than once. Those copies stay in the same split, so the test score is not inflated. "
        "The smallest class has 152 images and the largest has 5,507, so the loss is weighted by class size. "
        "The figure shows a few examples.",
    )


def method_slide(prs: Presentation) -> None:
    slide = content(prs, "2.  Experimental setup")
    bullets(
        slide,
        [
            "Images are resized to 224 × 224 and normalized with ImageNet statistics.",
            "Training augmentation consists of a random crop, horizontal and vertical flips, rotation up to 20°, and mild color jitter.",
            "Optimization uses AdamW, a cosine learning-rate schedule, weight decay of 1×10⁻⁴, dropout of 0.3, and gradient clipping.",
            "The checkpoint is selected by validation macro-F1. The test set is evaluated once.",
            "For the pretrained models, the backbone is frozen for one epoch and then fine-tuned for up to three epochs.",
            "The baseline network is trained from random initialization for six epochs.",
        ],
        0.7,
        1.5,
        11.9,
        5.2,
        22,
    )
    notes(
        slide,
        "All models use the same setup. Images are 224 by 224, with ImageNet normalization. "
        "During training I use a random crop, flips, a small rotation, and mild color jitter. "
        "The optimizer is AdamW, with a cosine learning-rate schedule, weight decay, and dropout. "
        "I choose the checkpoint from validation macro-F1, and I score the test set only once. "
        "For the pretrained models, I train the new classifier for one epoch with the backbone frozen, then fine-tune the full network for up to three epochs. "
        "The baseline is trained from scratch for six epochs.",
    )


def models_slide(prs: Presentation) -> None:
    slide = content(prs, "2.  Models")
    add_table(
        slide,
        ["Model", "Initialization", "Parameters", "Training"],
        [
            ["Four-block CNN", "Random", "0.40 million", "End to end, 6 epochs"],
            ["ResNet-50", "ImageNet", "23.59 million", "Frozen backbone, then fine-tuning"],
            ["EfficientNet-B0", "ImageNet", "4.06 million", "Frozen backbone, then fine-tuning"],
        ],
        0.7,
        1.55,
        11.9,
        2.2,
    )
    bullets(
        slide,
        [
            "The baseline has four convolutional blocks, global average pooling, and a linear classifier.",
            "ResNet-50 and EfficientNet-B0 retain their ImageNet backbones. A new 38-class layer replaces the original classifier.",
            "All three models use the same images, augmentation, class-weighted loss, and random seed (42).",
        ],
        0.7,
        4.15,
        11.9,
        2.5,
        20,
    )
    notes(
        slide,
        "There are three models. The first is a small convolutional network with four blocks and about 0.40 million parameters. It starts from random weights. "
        "ResNet-50 and EfficientNet-B0 start from ImageNet weights. I replace the final layer with a 38-class classifier. "
        "ResNet-50 has 23.59 million parameters. EfficientNet-B0 has 4.06 million, about one sixth as many. "
        "The data, the augmentation, the loss, and the random seed are the same for all three. The seed is 42.",
    )


def results_slide(prs, summary, eff, resnet, baseline, n_errors) -> None:
    slide = content(prs, "3.  Preliminary results")
    add_table(
        slide,
        ["Model", "Test accuracy", "Test macro-F1"],
        [
            ["CNN (from scratch)", pct(baseline["test_accuracy"]), pct(baseline["test_macro_f1"])],
            ["ResNet-50", pct(resnet["test_accuracy"]), pct(resnet["test_macro_f1"])],
            ["EfficientNet-B0", pct(eff["test_accuracy"]), pct(eff["test_macro_f1"])],
        ],
        0.7,
        1.5,
        7.4,
        2.15,
    )
    bullets(
        slide,
        [
            f"Each model is evaluated on the same {summary['test']['images']:,} test images.",
            "Both pretrained models exceed the 98% accuracy target.",
            "EfficientNet-B0 matches ResNet-50 with substantially fewer parameters.",
            f"EfficientNet-B0 misclassifies {n_errors} test images.",
            "The baseline remains about 10 percentage points lower.",
        ],
        8.4,
        1.5,
        4.4,
        4.8,
        18,
    )
    slide.shapes.add_picture(str(OUT / "comparison.png"), Inches(0.85), Inches(3.85), Inches(7.0), Inches(2.9))
    notes(
        slide,
        "These are test results on the same 10,938 images. "
        "The network trained from scratch reaches 89.7 percent accuracy and 87.7 percent macro-F1. "
        "ResNet-50 reaches 99.3 percent accuracy and 99.0 percent macro-F1. "
        "EfficientNet-B0 reaches 99.4 percent accuracy and 99.1 percent macro-F1. It misclassifies 69 images. "
        "Both pretrained models are above the 98 percent target. EfficientNet-B0 matches ResNet-50 with far fewer parameters. "
        "The baseline is about 10 points lower. That gap is the main result so far.",
    )


def training_slide(prs, head, final_val) -> None:
    slide = content(prs, "3.  Training")
    slide.shapes.add_picture(str(OUT / "training_curves.png"), Inches(0.4), Inches(1.35), Inches(8.0), Inches(5.4))
    bullets(
        slide,
        [
            f"With the backbone frozen, EfficientNet-B0 reaches validation accuracy of {pct(head['val_accuracy'])} and macro-F1 of {pct(head['val_macro_f1'])}.",
            f"After fine-tuning, validation accuracy is {pct(final_val['val_accuracy'])} and macro-F1 is {pct(final_val['val_macro_f1'])}.",
            "ResNet-50 follows a similar curve.",
            "The baseline is still improving at epoch 6 and remains below the pretrained models.",
        ],
        8.45,
        1.55,
        4.4,
        5.1,
        18,
    )
    notes(
        slide,
        "This figure is validation performance during training. "
        "With the EfficientNet backbone frozen, one epoch already reaches 91.1 percent accuracy and 88.6 percent macro-F1. "
        "After three epochs of fine-tuning, validation accuracy is 99.3 percent and macro-F1 is 99.2 percent. "
        "ResNet-50 follows the same pattern. "
        "The baseline, the lower curve, is still rising at epoch 6. A longer run may improve it, but it is not at the pretrained models yet.",
    )


def errors_slide(prs: Presentation) -> None:
    slide = content(prs, "3.  Error analysis")
    slide.shapes.add_picture(
        str(OUT / "efficientnet_b0" / "confusions.png"),
        Inches(0.35),
        Inches(1.35),
        Inches(7.3),
        Inches(5.35),
    )
    bullets(
        slide,
        [
            "Errors occur within the same crop.",
            "The most frequent confusion is between corn gray leaf spot and northern leaf blight.",
            "A second group involves tomato leaf-spot diseases.",
            "Grad-CAM places about 85% of the activation on the leaf rather than the background.",
            "This check uses laboratory images only. It does not establish performance on field photographs.",
        ],
        7.85,
        1.55,
        5.0,
        5.1,
        18,
    )
    notes(
        slide,
        "The remaining errors are within the same crop. "
        "The largest confusion is corn gray leaf spot with northern leaf blight. Tomato spot diseases form the other group. "
        "I also ran Grad-CAM on test images. About 85 percent of the highlighted region lies on the leaf rather than the plain background. "
        "These are laboratory photographs, so this does not show how the model will behave on a field image. "
        "To close: both pretrained models meet the target on PlantVillage. The comparisons still to do are three random seeds, the ablation studies, and PlantDoc. Thank you. I welcome questions.",
    )


def content(prs: Presentation, title: str):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    box = slide.shapes.add_textbox(Inches(0.55), Inches(0.32), Inches(12.2), Inches(0.6))
    write(box.text_frame.paragraphs[0], title, 28, NAVY, bold=True)
    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.05), Inches(12.2), Inches(0.015))
    rule.fill.solid()
    rule.fill.fore_color.rgb = LINE
    rule.line.fill.background()
    foot = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(12.2), Inches(0.28))
    write(foot.text_frame.paragraphs[0], "AIM 5007  ·  Mid-stage presentation  ·  Preethi Nanjunda Swamy", 12, MUTED)
    return slide


def write(paragraph, text, size, color, bold=False) -> None:
    paragraph.clear()
    paragraph.alignment = PP_ALIGN.LEFT
    run = paragraph.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = "Calibri"


def bullets(slide, items, left, top, width, height, size):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    frame = box.text_frame
    frame.word_wrap = True
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        write(paragraph, item, size, INK)
        paragraph.level = 0
        paragraph.space_after = Pt(12)
        # A simple academic bullet, set after the run is created.
        paragraph.font.size = Pt(size)
        if paragraph.runs:
            paragraph.runs[0].text = "–  " + item


def notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def add_table(slide, headers, rows, left, top, width, height):
    shape = slide.shapes.add_table(
        len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height)
    )
    table = shape.table
    for column, header in enumerate(headers):
        cell = table.cell(0, column)
        cell.text = header
        paint(cell, NAVY, WHITE, bold=True)
    for row_index, row in enumerate(rows):
        for column, value in enumerate(row):
            cell = table.cell(row_index + 1, column)
            cell.text = value
            paint(cell, ROW if row_index % 2 == 0 else WHITE, INK, bold=(column == 0))
    return table


def paint(cell, fill, font, bold=False) -> None:
    cell.fill.solid()
    cell.fill.fore_color.rgb = fill
    for paragraph in cell.text_frame.paragraphs:
        paragraph.font.size = Pt(15)
        paragraph.font.bold = bold
        paragraph.font.color.rgb = font
        paragraph.font.name = "Calibri"
        paragraph.alignment = PP_ALIGN.LEFT


if __name__ == "__main__":
    main()
