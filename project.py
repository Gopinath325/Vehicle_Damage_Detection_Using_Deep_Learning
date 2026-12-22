import os, json, random, argparse, csv
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent
DEFAULT_RAW = ROOT / "dataset" / "raw"
PROCESSED = ROOT / "dataset" / "processed_v2"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"
REPORTS = ROOT / "reports"

def locate_coco(raw=None):
    bases = [Path(raw)] if raw else [ROOT]
    for base in bases:
        if not base.exists():
            continue
        for p in base.rglob("CarDD_COCO"):
            if p.is_dir() and list(p.rglob("instances_*.json")):
                return p
        if list(base.rglob("instances_*.json")):
            return base
    raise FileNotFoundError(
        "CarDD_COCO / instances_*.json not found. Keep the original dataset inside the project folder."
    )

def prepare(raw=None):
    from PIL import Image

    coco_root = locate_coco(raw)
    json_files = list(coco_root.rglob("instances_*.json"))
    image_files = {}
    for p in coco_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg",".jpeg",".png",".bmp",".webp"}:
            image_files.setdefault(p.name, p)

    print("COCO folder:", coco_root)
    print("Annotation files:", len(json_files))
    print("Images indexed:", len(image_files))

    records = []
    for jf in json_files:
        stem = jf.stem.lower()
        if "train" in stem:
            split = "train"
        elif "val" in stem:
            split = "validation"
        elif "test" in stem:
            split = "test"
        else:
            continue

        with open(jf, encoding="utf-8") as f:
            data = json.load(f)

        cats = {c["id"]: c["name"] for c in data.get("categories", [])}
        imgs = {im["id"]: im for im in data.get("images", [])}

        for ann in data.get("annotations", []):
            im = imgs.get(ann.get("image_id"))
            if not im or not ann.get("bbox"):
                continue
            filename = Path(im["file_name"]).name
            src = image_files.get(filename)
            if src is None:
                continue
            records.append((
                split, src, cats.get(ann.get("category_id"), "Unknown"),
                ann["bbox"], ann.get("id", 0)
            ))

    if not records:
        raise RuntimeError("No annotated images matched. Check the COCO image folders and JSON files.")

    # If the dataset has no test annotation file, reserve whole validation images for testing.
    if not any(r[0] == "test" for r in records):
        val_names = list({str(r[1]) for r in records if r[0] == "validation"})
        random.Random(42).shuffle(val_names)
        test_names = set(val_names[:max(1, int(len(val_names) * 0.2))]) if len(val_names) > 1 else set()
        records = [
            ("test" if r[0] == "validation" and str(r[1]) in test_names else r[0],
             r[1], r[2], r[3], r[4])
            for r in records
        ]

    PROCESSED.mkdir(parents=True, exist_ok=True)
    manifest = PROCESSED / "manifest.csv"
    counts = defaultdict(int)
    rows = []

    for split, src, category, bbox, ann_id in records:
        try:
            with Image.open(src) as im:
                im = im.convert("RGB")
                x, y, w, h = map(float, bbox)
                W, H = im.size
                x1, y1 = max(0, int(x)), max(0, int(y))
                x2, y2 = min(W, int(x+w)), min(H, int(y+h))
                if x2 <= x1 or y2 <= y1:
                    continue
                crop = im.crop((x1,y1,x2,y2))
                safe = "".join(c if c.isalnum() else "_" for c in category)
                counts[(split, category)] += 1
                outdir = PROCESSED / split / safe
                outdir.mkdir(parents=True, exist_ok=True)
                outfile = outdir / f"{src.stem}_{ann_id}_{counts[(split,category)]}.jpg"
                if not outfile.exists():
                    crop.save(outfile, quality=92)
                rows.append([split, str(src), category, str(outfile)])
        except Exception as e:
            print("Skipped image:", src.name, e)

    with open(manifest, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split","source_image","category","crop_path"])
        writer.writerows(rows)

    print("\nPREPARATION COMPLETE")
    print("Total damage crops:", len(rows))
    print("Categories:", sorted({r[2] for r in rows}))
    for s in ["train","validation","test"]:
        print(s, sum(1 for r in rows if r[0] == s))
    print("Processed dataset:", PROCESSED)

def make_model(num_classes, pretrained=True):
    import torch.nn as nn
    from torchvision import models
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

def train(epochs=8, batch_size=32, lr=0.0003):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_dir = PROCESSED / "train"
    val_dir = PROCESSED / "validation"
    if not train_dir.exists() or not val_dir.exists():
        raise RuntimeError("Run the prepare command first.")
    train_tf = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
    val_ds = datasets.ImageFolder(val_dir, transform=eval_tf)
    if len(train_ds.classes) < 2:
        raise RuntimeError("At least two categories are required.")
    if train_ds.classes != val_ds.classes:
        raise RuntimeError("Train/validation category folders differ. Check dataset splits.")

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    model = make_model(len(train_ds.classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    best = 0.0
    history = []

    print("Training device:", device)
    print("Classes:", train_ds.classes)
    for epoch in range(epochs):
        model.train()
        loss_total, correct, total = 0.0, 0, 0
        for images, labels in train_dl:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for images, labels in val_dl:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                val_correct += (outputs.argmax(1) == labels).sum().item()
                val_total += labels.size(0)
        train_acc = correct / max(total, 1)
        val_acc = val_correct / max(val_total, 1)
        history.append({"epoch":epoch+1,"train_accuracy":train_acc,"validation_accuracy":val_acc})
        print(f"Epoch {epoch+1}/{epochs} | loss={loss_total/max(total,1):.4f} | train_acc={train_acc:.4f} | val_acc={val_acc:.4f}")

        if val_acc >= best:
            best = val_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": train_ds.classes,
                "best_validation_accuracy": best
            }, MODELS / "vehicle_damage_resnet18.pth")

    import pandas as pd
    pd.DataFrame(history).to_csv(OUTPUTS / "training_history.csv", index=False)
    print("Best model saved:", MODELS / "vehicle_damage_resnet18.pth")

def evaluate():
    import torch
    import pandas as pd
    import matplotlib.pyplot as plt
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

    checkpoint = MODELS / "vehicle_damage_resnet18.pth"
    test_dir = PROCESSED / "test"
    if not checkpoint.exists():
        raise FileNotFoundError("Trained model not found. Run training first.")
    if not test_dir.exists():
        raise FileNotFoundError("Test dataset not found. Run preparation first.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tf = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    ds = datasets.ImageFolder(test_dir, transform=tf)
    ckpt = torch.load(checkpoint, map_location=device)
    classes = ckpt["classes"]
    if ds.classes != classes:
        raise RuntimeError("Test classes do not match the trained model classes.")
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    model = make_model(len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in dl:
            pred = model(x.to(device)).argmax(1).cpu().tolist()
            y_pred.extend(pred)
            y_true.extend(y.tolist())

    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=classes, output_dict=True, zero_division=0)
    pd.DataFrame(report).transpose().to_csv(REPORTS / "classification_report.csv")
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(9,7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Vehicle Damage Classification - Confusion Matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i,j]), ha="center", va="center")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(OUTPUTS / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    with open(REPORTS / "evaluation_summary.txt","w",encoding="utf-8") as f:
        f.write(f"Test Accuracy: {acc:.4f}\n\n")
        f.write(classification_report(y_true, y_pred, target_names=classes, zero_division=0))
    print("Test accuracy:", round(acc,4))
    print("Classification report:", REPORTS / "classification_report.csv")
    print("Confusion matrix:", OUTPUTS / "confusion_matrix.png")

def gradcam(image_path):
    import torch
    import numpy as np
    import matplotlib.pyplot as plt
    from PIL import Image
    from torchvision import transforms

    checkpoint = MODELS / "vehicle_damage_resnet18.pth"
    if not checkpoint.exists():
        raise FileNotFoundError("Train the model before Grad-CAM.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(checkpoint, map_location=device)
    classes = ckpt["classes"]
    model = make_model(len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    activations, gradients = {}, {}
    target_layer = model.layer4[-1].conv2
    target_layer.register_forward_hook(lambda m, i, o: activations.update({"value": o}))
    target_layer.register_full_backward_hook(lambda m, gi, go: gradients.update({"value": go[0]}))

    img = Image.open(image_path).convert("RGB")
    tf = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    x = tf(img).unsqueeze(0).to(device)
    model.zero_grad()
    scores = model(x)
    class_id = int(scores.argmax(1).item())
    scores[0, class_id].backward()

    weights = gradients["value"].mean(dim=(2,3), keepdim=True)
    cam = (weights * activations["value"]).sum(dim=1).squeeze()
    cam = torch.relu(cam)
    cam = cam.detach().cpu().numpy()
    cam = cam / (cam.max() + 1e-8)
    cam_img = Image.fromarray(np.uint8(cam * 255)).resize(img.size)
    heat = np.array(cam_img) / 255.0

    original = np.array(img)
    overlay = original.copy().astype(float)
    overlay[:,:,0] = np.clip(overlay[:,:,0] + heat * 150, 0, 255)
    result = np.uint8(0.55 * original + 0.45 * overlay)

    out = OUTPUTS / "gradcam_result.png"
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1); plt.imshow(img); plt.axis("off"); plt.title("Input image")
    plt.subplot(1,2,2); plt.imshow(result); plt.axis("off"); plt.title("Grad-CAM: " + classes[class_id])
    plt.tight_layout(); plt.savefig(out, dpi=160); plt.close()
    print("Predicted class:", classes[class_id])
    print("Grad-CAM saved:", out)

def main():
    parser = argparse.ArgumentParser(description="Vehicle Damage Classification Project")
    parser.add_argument("action", choices=["prepare","train","evaluate","gradcam"])
    parser.add_argument("--raw", default=None, help="Optional path to CarDD_COCO or its parent folder")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image", default=None)
    args = parser.parse_args()

    if args.action == "prepare":
        prepare(args.raw)
    elif args.action == "train":
        train(args.epochs, args.batch_size)
    elif args.action == "evaluate":
        evaluate()
    elif args.action == "gradcam":
        if not args.image:
            parser.error("gradcam requires --image path")
        gradcam(args.image)

if __name__ == "__main__":
    main()
