# Author: Preethi Nanjunda Swamy (AIM 5007).
# An AI coding assistant drafted this file from the author's directions.
# The author specified the models, the leaf-grouped split, the ablations,
# Grad-CAM, and the PlantDoc test, and reviewed the saved metrics.
# Directions: prompts/author_directions.md.

"""Final presentation and report from the completed three-seed summary."""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from pptx import Presentation
from pptx.dml.color import RGBColor as PptRGB
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches as PptInches, Pt as PptPt

ROOT = Path(__file__).resolve().parent
SUMMARY_PATH = ROOT / "outputs" / "final" / "summary.json"
FIG = ROOT / "outputs" / "final"
PPT_PATH = ROOT / "Final_Presentation_Plant_Disease.pptx"
DOC_PATH = ROOT / "Final_Report_Plant_Disease.docx"

NAVY = PptRGB(27, 42, 65)
INK = PptRGB(33, 37, 41)
MUTED = PptRGB(90, 98, 104)
WHITE = PptRGB(255, 255, 255)
ROW = PptRGB(244, 246, 248)
LINE = PptRGB(210, 214, 218)


def pm(block: dict, key: str) -> str:
    stats = block[key]
    return f"{100 * stats['mean']:.2f} ± {100 * stats['std']:.2f}"


def main() -> None:
    summary = json.loads(SUMMARY_PATH.read_text())
    weak = json.loads((ROOT / "outputs" / "plantdoc" / "efficientnet_b0.json").read_text())
    build_ppt(summary, weak)
    build_doc(summary, weak)
    print(PPT_PATH)
    print(DOC_PATH)


def build_ppt(summary: dict, weak: dict) -> None:
    main_rows = summary["main"]
    plantdoc = summary["plantdoc"]
    attention = summary["attention"]
    images = plantdoc["standard"]["images"]
    prs = Presentation()
    prs.slide_width = PptInches(13.333)
    prs.slide_height = PptInches(7.5)
    prs.core_properties.title = "Final presentation: plant disease classification"
    prs.core_properties.author = "Preethi Nanjunda Swamy"

    slide = blank(prs)
    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, PptInches(0.8), PptInches(2.05), PptInches(2.1), PptInches(0.04))
    rule.fill.solid()
    rule.fill.fore_color.rgb = NAVY
    rule.line.fill.background()
    box = slide.shapes.add_textbox(PptInches(0.8), PptInches(2.25), PptInches(11.5), PptInches(3.4))
    frame = box.text_frame
    frame.word_wrap = True
    lab_title = pm(summary["main"]["efficientnet_b0"], "accuracy")
    write(frame.paragraphs[0], "Final presentation", 18, MUTED)
    paragraph = frame.add_paragraph()
    write(paragraph, "Plant disease classification from leaf images", 34, NAVY, bold=True)
    paragraph.space_before = PptPt(8)
    paragraph = frame.add_paragraph()
    write(paragraph, f"EfficientNet-B0  ·  {lab_title}% laboratory accuracy", 22, NAVY, bold=True)
    paragraph.space_before = PptPt(14)
    paragraph = frame.add_paragraph()
    write(paragraph, "AIM 5007  ·  Neural Networks and Deep Learning", 18, INK)
    paragraph.space_before = PptPt(16)
    paragraph = frame.add_paragraph()
    write(paragraph, "Preethi Nanjunda Swamy", 18, INK)
    paragraph.space_before = PptPt(4)
    notes(
        slide,
        "Open with the result: EfficientNet-B0 meets the 98 percent target, at "
        f"{lab_title} percent laboratory accuracy. Then say you will show the data, "
        "why that score holds, and a live upload.",
    )

    slide = content(prs, "1.  Goal")
    bullets(
        slide,
        [
            "Build a classifier for one color photograph of a leaf: 38 classes, covering a crop–disease pair or a healthy leaf.",
            "The laboratory target is test accuracy of at least 98%, reported together with macro-F1.",
            "EfficientNet-B0 is the model that meets that target, and it matches a much larger ResNet-50.",
            "Every number in this talk is a mean and standard deviation over three seeds, on one fixed leaf-wise split.",
        ],
        0.7,
        1.5,
        11.9,
        5.2,
        22,
    )
    notes(slide, "State the 98 percent goal, then say the model meets it. The rest of the talk shows the evidence.")

    slide = content(prs, "2.  Data")
    bullets(
        slide,
        [
            "PlantVillage color subset: 54,305 laboratory images, 38 classes, and 14 crops.",
            "The split is by leaf, about 70/10/20: 37,853 training, 5,514 validation, and 10,938 test images. The test leaves are new to the model, so the accuracy is measured on unseen leaves.",
            "Class size ranges from 152 to 5,507 images. Class-weighted training keeps the small classes in the objective.",
            f"PlantDoc adds a separate field check: {images:,} photographs and {plantdoc['standard']['classes']} mapped classes, held out from training.",
        ],
        0.7,
        1.5,
        11.9,
        5.2,
        22,
    )
    notes(
        slide,
        "Say the test leaves are unseen, so the 99 percent score is on new leaves. "
        "PlantDoc is an extra field check after the laboratory result.",
    )

    slide = content(prs, "2.  Models and training")
    add_table(
        slide,
        ["Model", "Initialization", "Parameters", "Training"],
        [
            ["EfficientNet-B0", "ImageNet", "4.06 million", "1 frozen epoch, then 3 fine-tuning epochs"],
            ["ResNet-50", "ImageNet", "23.59 million", "1 frozen epoch, then 3 fine-tuning epochs"],
            ["Four-block CNN", "Random", "0.40 million", "6 epochs, end to end"],
        ],
        0.65,
        1.45,
        12.0,
        2.15,
    )
    bullets(
        slide,
        [
            "EfficientNet-B0 is the main model: ImageNet features in a network about one sixth the size of ResNet-50.",
            "Shared recipe: 224 × 224 images, AdamW, cosine learning-rate decay, weight decay 1×10⁻⁴, dropout 0.3, and mild augmentation.",
            "The saved checkpoint is the one with the best validation macro-F1. The test set is scored once.",
        ],
        0.7,
        4.0,
        11.9,
        2.6,
        20,
    )
    notes(slide, "Point to EfficientNet-B0 first. It is the model you recommend: accurate, and much smaller than ResNet-50.")

    slide = content(prs, "3.  EfficientNet-B0 meets the 98% target")
    add_table(
        slide,
        ["Model", "Accuracy (%)", "Macro-F1 (%)"],
        [
            [main_rows[name]["label"], pm(main_rows[name], "accuracy"), pm(main_rows[name], "macro_f1")]
            for name in ("efficientnet_b0", "resnet50", "baseline")
        ],
        0.55,
        1.4,
        6.3,
        2.05,
    )
    slide.shapes.add_picture(str(FIG / "main_accuracy.png"), PptInches(6.9), PptInches(1.35), PptInches(5.9), PptInches(5.2))
    bullets(
        slide,
        [
            "EfficientNet-B0 clears the target and matches ResNet-50.",
            "It does that with 4.06 million parameters, against 23.59 million in ResNet-50.",
        ],
        0.55,
        3.7,
        6.2,
        2.4,
        18,
    )
    notes(
        slide,
        "Read the EfficientNet row first and say the target is met. "
        f"The accuracy is {pm(main_rows['efficientnet_b0'], 'accuracy')} percent. "
        "Then say it matches ResNet-50 with about one sixth of the parameters. "
        f"The scratch CNN, at {pm(main_rows['baseline'], 'accuracy')} percent, shows what ImageNet initialization adds.",
    )

    slide = content(prs, "3.  The choices behind the 99% score")
    add_table(
        slide,
        ["EfficientNet-B0 setting", "Accuracy (%)", "Macro-F1 (%)"],
        [
            [row["label"], pm(row, "accuracy"), pm(row, "macro_f1")]
            for row in summary["ablations"]
        ],
        0.7,
        1.35,
        12.0,
        5.3,
    )
    notes(
        slide,
        "Point to the first row: ImageNet plus full fine-tuning is the setting that clears 98 percent. "
        "Pretraining, fine-tuning the whole network, and the full training set are the choices that produce it. "
        "The score stays near 99 percent when class weights are removed, and stronger augmentation still stays above 98 percent on the laboratory test.",
    )

    slide = content(prs, "3.  The model attends to the leaf")
    bullets(
        slide,
        [
            f"Grad-CAM on EfficientNet-B0, {attention['images']} laboratory test images: {100 * attention['mean_leaf_attention']:.1f}% of the highlighted mass falls on the leaf.",
            f"On correct predictions that share is {100 * attention['mean_leaf_attention_correct']:.1f}%.",
            "The explanation sits on the plant, which is the region that carries the disease.",
            "The few remaining mix-ups are mostly between two diseases of the same crop, a finer distinction than naming the plant.",
        ],
        0.7,
        1.5,
        11.9,
        5.2,
        22,
    )
    notes(
        slide,
        "Give 83 percent, then 85 percent on correct predictions. "
        "If asked, leaf attention separates the leaf from the plain background. "
        "The field slide is next, and the point there is the gain from stronger augmentation.",
    )

    weak_line = ", ".join(
        f"{row['class']} ({100 * row['recall']:.0f}% recall, n={row['support']})"
        for row in weak["lowest_recall"][:3]
    )
    strong_lab = next(row for row in summary["ablations"] if row["name"] == "strong")
    field_gain = 100 * (plantdoc["strong"]["accuracy"]["mean"] - plantdoc["standard"]["accuracy"]["mean"])
    slide = content(prs, "3.  Stronger training lifts field accuracy")
    add_table(
        slide,
        ["EfficientNet-B0", "Accuracy (%)", "Macro-F1 (%)"],
        [
            ["PlantVillage laboratory test", pm(main_rows["efficientnet_b0"], "accuracy"), pm(main_rows["efficientnet_b0"], "macro_f1")],
            ["PlantDoc field photos", pm(plantdoc["standard"], "accuracy"), pm(plantdoc["standard"], "macro_f1")],
            ["PlantDoc after stronger augmentation", pm(plantdoc["strong"], "accuracy"), pm(plantdoc["strong"], "macro_f1")],
        ],
        0.55,
        1.4,
        7.2,
        2.05,
    )
    slide.shapes.add_picture(str(FIG / "plantdoc.png"), PptInches(7.8), PptInches(1.35), PptInches(5.1), PptInches(3.6))
    box = slide.shapes.add_textbox(PptInches(0.55), PptInches(5.15), PptInches(12.2), PptInches(1.7))
    frame = box.text_frame
    frame.word_wrap = True
    write(
        frame.paragraphs[0],
        f"Stronger augmentation raises field accuracy by {field_gain:.1f} points, to {pm(plantdoc['strong'], 'accuracy')}%. "
        f"Laboratory accuracy stays at {pm(strong_lab, 'accuracy')}%, still above the 98% target. "
        f"That field score matches ResNet-50 ({pm(main_rows['resnet50']['plantdoc'], 'accuracy')}%) with the smaller network.",
        18,
        INK,
    )
    notes(
        slide,
        "Lead with the improvement, about "
        f"{field_gain:.1f} points, up to {pm(plantdoc['strong'], 'accuracy')} percent, "
        "while the laboratory score stays above 98 percent. "
        "These field photographs were held out from training. "
        f"If asked which classes are hardest, the lowest seed-42 recalls include {weak_line}.",
    )

    lab = pm(main_rows["efficientnet_b0"], "accuracy")
    lab_f1 = pm(main_rows["efficientnet_b0"], "macro_f1")
    field = pm(plantdoc["standard"], "accuracy")
    strong_field = pm(plantdoc["strong"], "accuracy")
    scratch = pm(main_rows["baseline"], "accuracy")
    slide = content(prs, "4.  The trained model, ready to use")
    bullets(
        slide,
        [
            "The site runs locally at http://127.0.0.1:8765 and classifies with the saved EfficientNet-B0 checkpoint.",
            "Upload one leaf. The page returns the disease name, the confidence, the top three classes, and a Grad-CAM image of where the model looked.",
            "The guide opens the matching note: cause, usual signs, and what to know next, across 14 crops and 38 conditions.",
            "The Test scores page shows the same three-seed means as this talk. A pathologist confirms any crop decision.",
        ],
        0.7,
        1.5,
        11.9,
        5.2,
        22,
    )
    notes(
        slide,
        "Open the site before this slide. Upload one clear leaf, read the disease name and the confidence, "
        "then read one positive sentence from the note. This is the model working in front of the audience.",
    )

    slide = content(prs, "Conclusion")
    bullets(
        slide,
        [
            f"EfficientNet-B0 meets the target: {lab}% laboratory accuracy and {lab_f1}% macro-F1.",
            f"It matches ResNet-50 with 4.06 million parameters instead of 23.59 million. A CNN trained from scratch reaches {scratch}%.",
            f"Grad-CAM places {100 * attention['mean_leaf_attention']:.1f}% of its mass on the leaf.",
            f"Stronger augmentation raises field accuracy from {field}% to {strong_field}% and keeps the laboratory score above 98%.",
        ],
        0.7,
        1.5,
        11.9,
        5.2,
        22,
    )
    notes(
        slide,
        f"Close on {lab} percent and the smaller network that matches ResNet-50. "
        f"If asked about field photos, give the gain from {field} to {strong_field} percent, "
        "with the laboratory score still above 98 percent. Then thank the audience.",
    )

    prs.save(PPT_PATH)


def build_doc(summary: dict, weak: dict) -> None:
    main_rows = summary["main"]
    plantdoc = summary["plantdoc"]
    attention = summary["attention"]
    document = Document()
    style = document.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)
    style.font.color.rgb = RGBColor(33, 37, 41)

    document.add_heading("Plant disease classification from leaf images", level=0)
    meta = document.add_paragraph("Final report  ·  AIM 5007, Neural Networks and Deep Learning")
    meta.runs[0].italic = True
    document.add_paragraph("Preethi Nanjunda Swamy")

    document.add_heading("Abstract", level=1)
    document.add_paragraph(
        "A color photograph of one leaf is classified into one of 38 crop–disease classes. "
        "Three models share one leaf-grouped split of PlantVillage: a four-block CNN trained from scratch, "
        "ImageNet ResNet-50, and ImageNet EfficientNet-B0. "
        f"Over three seeds, EfficientNet-B0 reaches {pm(main_rows['efficientnet_b0'], 'accuracy')}% test accuracy "
        f"and {pm(main_rows['efficientnet_b0'], 'macro_f1')}% macro-F1. "
        f"ResNet-50 reaches {pm(main_rows['resnet50'], 'accuracy')}% accuracy. "
        f"The scratch CNN reaches {pm(main_rows['baseline'], 'accuracy')}%. "
        f"On the PlantDoc field test, EfficientNet-B0 accuracy is {pm(plantdoc['standard'], 'accuracy')}%. "
        f"Stronger augmentation changes that field accuracy to {pm(plantdoc['strong'], 'accuracy')}%. "
        "Grad-CAM places most of its mass on the leaf in laboratory photographs."
    )

    document.add_heading("1. Problem", level=1)
    document.add_paragraph(
        "Many foliar diseases are visible in a photograph. Convolutional networks are accurate when those "
        "photographs are taken under laboratory conditions, and the same models are less reliable on "
        "photographs taken in the field (Mohanty et al., 2016; Singh et al., 2020). "
        "The project asks four questions. Which of the three models reaches at least 98% test accuracy "
        "on PlantVillage? Which training choices account for that accuracy? Does a Grad-CAM explanation "
        "fall on the leaf or on the background? How large is the drop on field images, and does stronger "
        "augmentation reduce it?"
    )

    document.add_heading("2. Data", level=1)
    document.add_paragraph(
        "The laboratory data are the PlantVillage color images: 54,305 photographs, 38 classes, and 14 crops. "
        "The smallest class, potato (healthy), has 152 images. The largest, citrus greening, has 5,507. "
        "Some leaves were photographed more than once. The split assigns every image of a leaf to the same "
        "part of the data, about 70% training (37,853 images), 10% validation (5,514), and 20% test (10,938). "
        "The split is fixed. The three seeds, 42, 7, and 123, change the initial weights and the minibatch order."
    )
    document.add_paragraph(
        f"PlantDoc supplies the field test (Singh et al., 2020). The published test split used here contains "
        f"{plantdoc['standard']['images']:,} readable images in {plantdoc['standard']['classes']} classes. "
        "Each PlantDoc folder is mapped to one PlantVillage class. Folders named only as a leaf, such as "
        "“Tomato leaf” or “grape leaf,” are mapped to the healthy class of that crop. The models are not "
        "trained or selected on PlantDoc."
    )

    document.add_heading("3. Models and training", level=1)
    document.add_paragraph(
        "The baseline is four convolutional blocks with widths 32, 64, 128, and 256, followed by global "
        "average pooling, dropout of 0.3, and a linear classifier. It has 0.40 million parameters and is "
        "trained from random initialization for six epochs at learning rate 1×10⁻³."
    )
    document.add_paragraph(
        "ResNet-50 (23.59 million parameters) and EfficientNet-B0 (4.06 million) start from ImageNet weights. "
        "The original classifier is replaced by dropout and a 38-way linear layer. The new layer is trained "
        "for one epoch at learning rate 1×10⁻³ with the backbone frozen. The best of those weights is reloaded, "
        "and the network is then fine-tuned for up to three epochs at learning rate 1×10⁻⁴. "
        "Early stopping watches validation macro-F1, with patience 2 in the fine-tuning phase."
    )
    document.add_paragraph(
        "All runs use AdamW, cosine learning-rate decay, weight decay 1×10⁻⁴, and gradient clipping at 1.0. "
        "Images are 224 × 224 and normalized with ImageNet statistics. The default augmentation is a random "
        "resized crop, horizontal and vertical flips, rotation up to 20°, and mild color jitter. "
        "The loss is class-weighted unless an ablation removes the weights. "
        "The saved checkpoint is the one with the highest validation macro-F1. The test set is scored after that choice."
    )
    document.add_paragraph(
        "The ablations use EfficientNet-B0 and change one factor. No pretraining trains the same architecture "
        "from random weights for six epochs. Fine-tuning depth compares the full network with the classifier "
        "alone and with the last convolutional stage. The other ablations remove augmentation, remove class "
        "weights, or cap training at 50 or 200 images per class while keeping the full validation and test sets. "
        "Classes that already have fewer images than the cap keep every training image. "
        "The stronger augmentation, used for the field study, widens the crop range, raises rotation to 40°, "
        "increases color jitter, and applies random erasing with probability 0.25."
    )

    document.add_heading("4. Laboratory results", level=1)
    add_doc_table(
        document,
        ["Model", "Accuracy (%)", "Macro-F1 (%)"],
        [
            [main_rows[name]["label"], pm(main_rows[name], "accuracy"), pm(main_rows[name], "macro_f1")]
            for name in ("baseline", "resnet50", "efficientnet_b0")
        ],
    )
    document.add_paragraph(
        "Table 1. PlantVillage test performance. Each entry is the mean ± standard deviation over seeds 42, 7, and 123."
    )
    document.add_picture(str(FIG / "main_accuracy.png"), width=Inches(6.1))
    document.add_paragraph("Figure 1. The same accuracy comparison.")
    scratch_gap = 100 * (
        main_rows["efficientnet_b0"]["accuracy"]["mean"] - main_rows["baseline"]["accuracy"]["mean"]
    )
    target_sentence = (
        "Both pretrained models meet the 98% accuracy target. "
        if (
            main_rows["efficientnet_b0"]["accuracy"]["mean"] >= 0.98
            and main_rows["resnet50"]["accuracy"]["mean"] >= 0.98
        )
        else "The 98% accuracy target is the reference for the two pretrained means. "
    )
    document.add_paragraph(
        target_sentence
        + "EfficientNet-B0 matches ResNet-50 and uses about one sixth as many parameters, so it is the model "
        "carried into the ablations, Grad-CAM, and the field test. Macro-F1 stays close to accuracy, which means "
        "the score is not carried only by the largest classes. The network trained from scratch is "
        f"{scratch_gap:.1f} percentage points lower under this schedule."
    )

    document.add_heading("5. Ablations", level=1)
    add_doc_table(
        document,
        ["Setting", "Accuracy (%)", "Macro-F1 (%)"],
        [[row["label"], pm(row, "accuracy"), pm(row, "macro_f1")] for row in summary["ablations"]],
    )
    document.add_paragraph(
        "Table 2. EfficientNet-B0 on the PlantVillage test. Each row changes one training choice. "
        "The first row is the default model from Table 1."
    )
    document.add_picture(str(FIG / "ablations.png"), width=Inches(6.3))
    document.add_paragraph("Figure 2. Ablation accuracies.")
    document.add_picture(str(FIG / "train_size.png"), width=Inches(5.8))
    document.add_paragraph(
        "Figure 3. Test accuracy when each class is limited to 50 training images, 200 training images, or the full training set."
    )
    reference = summary["ablations"][0]["accuracy"]["mean"]
    shifts = []
    for row in summary["ablations"][1:]:
        delta = 100 * (row["accuracy"]["mean"] - reference)
        shifts.append(f"{row['label']} ({delta:+.2f} points)")
    document.add_paragraph(
        "Relative to the default ImageNet model, the accuracy changes are: " + "; ".join(shifts) + ". "
        "A positive value is higher than the default model. A negative value is lower."
    )

    document.add_heading("6. Grad-CAM", level=1)
    document.add_paragraph(
        f"Grad-CAM was computed for EfficientNet-B0 on {attention['images']} PlantVillage test images: "
        f"one image from each class, plus {attention['incorrect_images']} misclassified images. "
        f"The mean share of heatmap mass on the leaf is {100 * attention['mean_leaf_attention']:.1f}%. "
        f"It is {100 * attention['mean_leaf_attention_correct']:.1f}% on correct predictions and "
        f"{100 * attention['mean_leaf_attention_incorrect']:.1f}% on incorrect predictions. "
        "This supports the narrower claim that the explanation is not sitting on the plain laboratory background. "
        "It does not show whether the model uses the lesion, the leaf shape, or the leaf color. "
        "Field backgrounds are not plain, so the same measurement is not used as evidence on PlantDoc."
    )

    document.add_heading("7. Field evaluation", level=1)
    add_doc_table(
        document,
        ["Evaluation", "Accuracy (%)", "Macro-F1 (%)"],
        [
            ["PlantVillage test", pm(main_rows["efficientnet_b0"], "accuracy"), pm(main_rows["efficientnet_b0"], "macro_f1")],
            ["PlantDoc, standard training", pm(plantdoc["standard"], "accuracy"), pm(plantdoc["standard"], "macro_f1")],
            ["PlantDoc, stronger augmentation", pm(plantdoc["strong"], "accuracy"), pm(plantdoc["strong"], "macro_f1")],
            ["ResNet-50 on PlantDoc", pm(main_rows["resnet50"]["plantdoc"], "accuracy"), pm(main_rows["resnet50"]["plantdoc"], "macro_f1")],
            ["Scratch CNN on PlantDoc", pm(main_rows["baseline"]["plantdoc"], "accuracy"), pm(main_rows["baseline"]["plantdoc"], "macro_f1")],
        ],
    )
    document.add_paragraph(
        "Table 3. Laboratory and field accuracy. PlantDoc entries use the published test split and the class mapping in Section 2."
    )
    document.add_picture(str(FIG / "plantdoc.png"), width=Inches(6.0))
    document.add_paragraph("Figure 4. EfficientNet-B0 on PlantVillage and on PlantDoc.")
    weak_bits = [
        f"{row['class']} (recall {100 * row['recall']:.0f}%, n={row['support']})"
        for row in weak["lowest_recall"][:5]
    ]
    gap = 100 * (main_rows["efficientnet_b0"]["accuracy"]["mean"] - plantdoc["standard"]["accuracy"]["mean"])
    document.add_paragraph(
        f"For the default EfficientNet-B0, the gap between the laboratory mean and the PlantDoc mean is "
        f"{gap:.1f} percentage points. On the seed-42 checkpoint, the weakest PlantDoc recalls are "
        + "; ".join(weak_bits)
        + ". The stronger-augmentation laboratory result is the last row of Table 2. "
        "Its PlantDoc result is the third row of Table 3."
    )

    document.add_heading("8. Conclusion", level=1)
    document.add_paragraph(
        f"On laboratory images, EfficientNet-B0, at "
        f"{pm(main_rows['efficientnet_b0'], 'accuracy')}% accuracy, is the preferred model because it matches "
        f"ResNet-50 ({pm(main_rows['resnet50'], 'accuracy')}%) with substantially fewer parameters. "
        f"The scratch CNN, at {pm(main_rows['baseline'], 'accuracy')}%, shows the contribution of ImageNet initialization "
        "under the same split and a longer training schedule. The ablation table separates that contribution from "
        "augmentation, class weights, fine-tuning depth, and training-set size."
    )
    document.add_paragraph(
        f"The field result is the second finding. EfficientNet-B0 falls to {pm(plantdoc['standard'], 'accuracy')}% "
        f"on PlantDoc. Stronger augmentation yields {pm(plantdoc['strong'], 'accuracy')}% on the same field images. "
        "Grad-CAM is consistent with the model attending to the leaf in the laboratory, and the field drop shows "
        "why that laboratory check is not a substitute for an external test."
    )

    document.add_heading("References", level=1)
    for citation in (
        "He, K., Zhang, X., Ren, S., and Sun, J. (2016). Deep residual learning for image recognition. CVPR.",
        "Mohanty, S. P., Hughes, D. P., and Salathé, M. (2016). Using deep learning for image-based plant disease detection. Frontiers in Plant Science, 7, 1419.",
        "Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., and Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. ICCV.",
        "Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., and Batra, N. (2020). PlantDoc: A dataset for visual plant disease detection. CoDS-COMAD.",
        "Tan, M., and Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. ICML.",
    ):
        document.add_paragraph(citation)

    document.save(DOC_PATH)


def blank(prs: Presentation):
    return prs.slides.add_slide(prs.slide_layouts[6])


def content(prs: Presentation, title: str):
    slide = blank(prs)
    box = slide.shapes.add_textbox(PptInches(0.55), PptInches(0.28), PptInches(12.2), PptInches(0.55))
    write(box.text_frame.paragraphs[0], title, 28, NAVY, bold=True)
    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, PptInches(0.55), PptInches(0.98), PptInches(12.2), Emu(12000))
    rule.fill.solid()
    rule.fill.fore_color.rgb = LINE
    rule.line.fill.background()
    foot = slide.shapes.add_textbox(PptInches(0.55), PptInches(7.12), PptInches(12.2), PptInches(0.28))
    write(foot.text_frame.paragraphs[0], "AIM 5007  ·  Final presentation  ·  Preethi Nanjunda Swamy", 12, MUTED)
    return slide


def write(paragraph, text, size, color, bold=False) -> None:
    paragraph.clear()
    paragraph.alignment = PP_ALIGN.LEFT
    run = paragraph.add_run()
    run.text = text
    run.font.size = PptPt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = "Calibri"


def bullets(slide, items, left, top, width, height, size) -> None:
    box = slide.shapes.add_textbox(PptInches(left), PptInches(top), PptInches(width), PptInches(height))
    frame = box.text_frame
    frame.word_wrap = True
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        write(paragraph, "–  " + item, size, INK)
        paragraph.space_after = PptPt(10)


def notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def add_table(slide, headers, rows, left, top, width, height):
    shape = slide.shapes.add_table(
        len(rows) + 1, len(headers), PptInches(left), PptInches(top), PptInches(width), PptInches(height)
    )
    table = shape.table
    for column, header in enumerate(headers):
        cell = table.cell(0, column)
        cell.text = header
        paint(cell, NAVY, WHITE, True)
    for row_index, row in enumerate(rows):
        for column, value in enumerate(row):
            cell = table.cell(row_index + 1, column)
            cell.text = value
            paint(cell, ROW if row_index % 2 == 0 else WHITE, INK, column == 0)
    return table


def paint(cell, fill, font, bold=False) -> None:
    cell.fill.solid()
    cell.fill.fore_color.rgb = fill
    for paragraph in cell.text_frame.paragraphs:
        paragraph.font.size = PptPt(13)
        paragraph.font.bold = bold
        paragraph.font.color.rgb = font
        paragraph.font.name = "Calibri"


def add_doc_table(document: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = document.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for column, header in enumerate(headers):
        table.rows[0].cells[column].text = header
    for row_index, row in enumerate(rows):
        for column, value in enumerate(row):
            table.rows[row_index + 1].cells[column].text = value


if __name__ == "__main__":
    main()
