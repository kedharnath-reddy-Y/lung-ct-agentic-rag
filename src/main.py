"""
============================================================================
 MAIN.PY — Run the Agentic Diagnostic Pipeline
============================================================================
 This is the entry point for running the Phase 2 agentic pipeline.

 Usage:
    # From the majorProject directory:
    python -m src.main path/to/ct_scan.png

    # Or run on a test image:
    python -m src.main --demo

    # Run on multiple images:
    python -m src.main image1.png image2.png image3.png
============================================================================
"""

import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

from src.agents.supervisor_graph import run_diagnostic_pipeline
from src.config import DATA_DIR, OUTPUT_DIR


def print_banner():
    """Print the startup banner."""
    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║  🫁 Agentic RAG-Based Lung Cancer Classification           ║")
    print("║  Phase 2: Multi-Agent Diagnostic Pipeline (LangGraph)      ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print()


def find_demo_images(num_images: int = 4) -> list[str]:
    """
    Find sample images from the test dataset (one per class if possible).
    """
    test_dir = DATA_DIR / "test"

    if not test_dir.exists():
        print(f"⚠️ Test data directory not found: {test_dir}")
        print("   Make sure you're running from the majorProject directory.")
        return []

    images = []
    classes = ["adenocarcinoma", "large.cell.carcinoma", "normal", "squamous.cell.carcinoma"]

    for cls in classes:
        cls_dir = test_dir / cls
        if cls_dir.exists():
            # Get the first image from each class
            for ext in ("*.png", "*.jpg", "*.jpeg"):
                img_files = sorted(cls_dir.glob(ext))
                if img_files:
                    images.append(str(img_files[0]))
                    break

        if len(images) >= num_images:
            break

    return images


def run_single(image_path: str, verbose: bool = True) -> dict:
    """
    Run the pipeline on a single image and print the report.

    Args:
        image_path: Path to the CT scan image.
        verbose: Whether to print the full report.

    Returns:
        The final diagnostic state dictionary.
    """
    if verbose:
        print(f"🔄 Processing: {Path(image_path).name}")
        print(f"   Full path:  {image_path}")
        print("─" * 62)

    # Run the pipeline
    result = run_diagnostic_pipeline(image_path)

    # Print the report
    if verbose:
        report = result.get("final_report") or result.get("preprocessing_notes")
        print(report)
        print()

    return result


def run_demo():
    """Run the pipeline on sample test images (one per class)."""
    print("🎯 Demo mode: Running on sample test images...")
    print()

    images = find_demo_images()

    if not images:
        print("❌ No test images found. Make sure the Data directory exists.")
        print(f"   Expected location: {DATA_DIR / 'test'}")
        sys.exit(1)

    print(f"📋 Found {len(images)} test images:")
    for img in images:
        print(f"   • {Path(img).parent.name}/{Path(img).name}")
    print()

    # Run pipeline on each image
    results = []
    for i, image_path in enumerate(images, 1):
        print(f"\n{'━' * 62}")
        print(f"  CASE {i}/{len(images)}")
        print(f"{'━' * 62}")

        result = run_single(image_path, verbose=True)
        results.append(result)

    # Print summary
    print("\n" + "═" * 62)
    print("  📊 PIPELINE EXECUTION SUMMARY")
    print("═" * 62)

    for i, (img, result) in enumerate(zip(images, results), 1):
        pred = result.get("prediction", {})
        label = pred.get("predicted_label", "N/A") if pred else "FAILED"
        conf  = pred.get("confidence", 0) if pred else 0
        risk  = result.get("risk_level", "?")
        esc   = "⚠️ YES" if result.get("needs_escalation") else "No"
        verified = "✅" if result.get("verification_result") else "⚠️"

        class_dir = Path(img).parent.name
        print(
            f"  Case {i}: [{class_dir:25s}] → {label:25s} "
            f"({conf:.1%}) Risk: {risk:8s} Escalate: {esc}  Verified: {verified}"
        )

    print()
    print(f"📁 Reports saved to: {OUTPUT_DIR / 'reports'}")
    print(f"🔥 Grad-CAMs saved to: {OUTPUT_DIR / 'gradcam'}")
    print()

    return results


def main():
    """Main entry point with argument parsing."""
    parser = argparse.ArgumentParser(
        description="🫁 Agentic RAG Lung Cancer Diagnostic Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.main --demo                    # Run on sample test images
  python -m src.main scan.png                  # Run on a single image
  python -m src.main img1.png img2.png         # Run on multiple images
        """,
    )
    parser.add_argument(
        "images",
        nargs="*",
        help="Path(s) to CT scan image(s) to analyze",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run on sample test images (one per class)",
    )

    args = parser.parse_args()

    print_banner()

    if args.demo:
        run_demo()
    elif args.images:
        for image_path in args.images:
            if not Path(image_path).exists():
                print(f"❌ File not found: {image_path}")
                continue
            run_single(image_path)
    else:
        # No arguments — run demo by default
        print("No images specified. Running demo mode...")
        print("(Use --help to see usage options)")
        print()
        run_demo()


if __name__ == "__main__":
    main()
