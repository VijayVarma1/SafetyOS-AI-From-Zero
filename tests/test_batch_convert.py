import tempfile
from pathlib import Path

from data.batch_convert import (
    build_manifest,
    build_marker_command,
    discover_pdfs,
    markdown_exists,
    output_dir_for,
)


def main():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        input_dir = root / "incoming"
        output_dir = root / "converted"
        manifest = root / "manifest.csv"
        input_dir.mkdir()

        pdf1 = input_dir / "A report.pdf"
        pdf2 = input_dir / "B report.pdf"
        ignored = input_dir / "ignore.txt"

        pdf1.write_bytes(b"PDF-A")
        pdf2.write_bytes(b"PDF-B")
        ignored.write_text("ignore", encoding="utf-8")

        pdfs = discover_pdfs(input_dir)
        assert pdfs == sorted([pdf1, pdf2])

        assert build_manifest(input_dir, manifest) == 2
        assert manifest.exists()

        destination = output_dir_for(pdf1, output_dir)
        destination.mkdir(parents=True)
        (destination / "document.md").write_text(
            "# Test", encoding="utf-8"
        )

        assert markdown_exists(destination)

        command = build_marker_command(pdf1, destination)
        expected = [
            "marker_single",
            str(pdf1),
            "--mode", "fast",
            "--disable_ocr",
            "--disable_image_extraction",
            "--output_format", "markdown",
            "--output_dir", str(destination),
        ]
        assert command == expected

        second_destination = output_dir_for(pdf2, output_dir)
        assert destination != second_destination

    print("PDF DISCOVERY: PASS")
    print("PROVENANCE MANIFEST: PASS")
    print("UNIQUE OUTPUT PATHS: PASS")
    print("MARKER COMMAND PROFILE: PASS")
    print("RESUMABLE OUTPUT CHECK: PASS")
    print("BATCH CONVERTER TESTS PASSED")


if __name__ == "__main__":
    main()
