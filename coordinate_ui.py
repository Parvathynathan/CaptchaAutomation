from __future__ import annotations

import argparse
import threading
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from app.schemas.responses import BoundingBox
from client import ClientError, analyze_image
from playwright_preview import PlaywrightCursorPreview


CANVAS_WIDTH = 760
CANVAS_HEIGHT = 560


@dataclass(frozen=True)
class PreviewTarget:
    label: str
    confidence: float
    bbox: BoundingBox
    is_candidate: bool = False

    @property
    def center(self) -> tuple[float, float]:
        return (
            (self.bbox.x1 + self.bbox.x2) / 2,
            (self.bbox.y1 + self.bbox.y2) / 2,
        )


def image_to_canvas_point(
    x: float,
    y: float,
    image_width: int,
    image_height: int,
    canvas_width: int,
    canvas_height: int,
) -> tuple[float, float]:
    if min(image_width, image_height, canvas_width, canvas_height) <= 0:
        raise ValueError("Image and canvas dimensions must be positive.")
    if not (0 <= x <= image_width and 0 <= y <= image_height):
        raise ValueError("Image coordinates must be within image bounds.")

    scale = min(canvas_width / image_width, canvas_height / image_height)
    displayed_width = image_width * scale
    displayed_height = image_height * scale
    offset_x = (canvas_width - displayed_width) / 2
    offset_y = (canvas_height - displayed_height) / 2
    return offset_x + x * scale, offset_y + y * scale


def _targets_from_response(response, include_candidates: bool) -> list[PreviewTarget]:
    targets = [
        PreviewTarget(
            label=detection.label,
            confidence=detection.confidence,
            bbox=detection.bbox,
        )
        for detection in response.detections
    ]
    if include_candidates:
        returned = {
            (
                detection.label,
                detection.confidence,
                detection.bbox.x1,
                detection.bbox.y1,
                detection.bbox.x2,
                detection.bbox.y2,
            )
            for detection in response.detections
        }
        targets.extend(
            PreviewTarget(
                label=candidate.label,
                confidence=candidate.confidence,
                bbox=candidate.bbox,
                is_candidate=True,
            )
            for candidate in response.diagnostics.candidates
            if candidate.confidence < response.diagnostics.confidence_threshold
            and (
                candidate.label,
                candidate.confidence,
                candidate.bbox.x1,
                candidate.bbox.y1,
                candidate.bbox.x2,
                candidate.bbox.y2,
            ) not in returned
        )
    return targets


class CoordinatePreviewApp:
    def __init__(
        self,
        root: tk.Tk,
        *,
        image_path: Path | None = None,
        instruction: str = "a bicycle with handlebars and two wheels",
        api_url: str | None = None,
        timeout: float = 300,
    ):
        self.root = root
        self.root.title("Detection Coordinates - Playwright Preview")
        self.root.minsize(1120, 700)
        self.image_path = tk.StringVar(value=str(image_path or ""))
        self.instruction = tk.StringVar(value=instruction)
        self.api_url = api_url
        self.timeout = timeout
        self.show_candidates = tk.BooleanVar(value=True)

        self._response = None
        self._targets: list[PreviewTarget] = []
        self._photo: ImageTk.PhotoImage | None = None
        self._canvas_image_id: int | None = None
        self._image_draw_origin = (0.0, 0.0)
        self._image_draw_scale = 1.0
        self._box_ids: list[int] = []
        self._marker_ids: list[int] = []
        self._playwright_preview = PlaywrightCursorPreview(
            self._set_playwright_status
        )

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        if image_path is not None:
            self.root.after_idle(self._show_image, Path(image_path))

    def _build_ui(self) -> None:
        controls = ttk.Frame(self.root, padding=10)
        controls.pack(fill="x")

        ttk.Label(controls, text="Image").grid(row=0, column=0, sticky="w")
        ttk.Entry(controls, textvariable=self.image_path, width=70).grid(
            row=0, column=1, padx=6, sticky="ew"
        )
        ttk.Button(controls, text="Browse...", command=self._browse).grid(
            row=0, column=2
        )

        ttk.Label(controls, text="Instruction").grid(
            row=1, column=0, sticky="w", pady=(8, 0)
        )
        ttk.Entry(controls, textvariable=self.instruction, width=70).grid(
            row=1, column=1, padx=6, sticky="ew", pady=(8, 0)
        )
        self.analyze_button = ttk.Button(
            controls,
            text="Analyze image",
            command=self._start_analysis,
        )
        self.analyze_button.grid(row=1, column=2, pady=(8, 0))
        controls.columnconfigure(1, weight=1)

        options = ttk.Frame(self.root, padding=(10, 0))
        options.pack(fill="x")
        ttk.Checkbutton(
            options,
            text="Also list below-threshold model candidates",
            variable=self.show_candidates,
            command=self._refresh_targets,
        ).pack(side="left")
        self.status = tk.StringVar(
            value="Choose an image and analyze it to show detection coordinates."
        )
        ttk.Label(options, textvariable=self.status).pack(side="right")

        content = ttk.Frame(self.root, padding=10)
        content.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(
            content,
            width=CANVAS_WIDTH,
            height=CANVAS_HEIGHT,
            background="#20242b",
            highlightthickness=0,
        )
        self.canvas.pack(side="left", fill="both", expand=True)

        sidebar = ttk.Frame(content, padding=(12, 0, 0, 0), width=330)
        sidebar.pack(side="right", fill="y")
        sidebar.pack_propagate(False)
        ttk.Label(sidebar, text="Detections and center coordinates").pack(
            anchor="w", pady=(0, 6)
        )
        self.target_list = tk.Listbox(sidebar, height=18, width=42)
        self.target_list.pack(fill="x")
        self.target_list.bind("<<ListboxSelect>>", self._selection_changed)

        self.coordinate_text = tk.StringVar(
            value="Select a detection to see its center (x, y)."
        )
        ttk.Label(
            sidebar,
            textvariable=self.coordinate_text,
            justify="left",
            wraplength=310,
        ).pack(anchor="w", pady=12)

        self.move_button = ttk.Button(
            sidebar,
            text="Move preview marker to center",
            command=self._move_preview_marker,
            state="disabled",
        )
        self.move_button.pack(fill="x", pady=(0, 8))
        self.playwright_button = ttk.Button(
            sidebar,
            text="Start Playwright: visit all coordinates",
            command=self._start_playwright_preview,
            state="disabled",
        )
        self.playwright_button.pack(fill="x", pady=(0, 8))
        self.close_browser_button = ttk.Button(
            sidebar,
            text="Close Playwright preview",
            command=self._close_playwright_preview,
            state="disabled",
        )
        self.close_browser_button.pack(fill="x", pady=(0, 8))
        ttk.Label(
            sidebar,
            text=(
                "Playwright visits every listed coordinate in order, pausing "
                "3 seconds between positions. It only moves the pointer over "
                "this local image preview; it does not click or browse external pages."
            ),
            wraplength=310,
            justify="left",
        ).pack(anchor="w")

    def _browse(self) -> None:
        selected = filedialog.askopenfilename(
            title="Choose an image",
            filetypes=[
                ("Supported images", "*.png *.jpg *.jpeg *.webp"),
                ("All files", "*.*"),
            ],
        )
        if selected:
            self.image_path.set(selected)
            self._show_image(Path(selected))

    def _show_image(self, path: Path) -> None:
        try:
            with Image.open(path) as source:
                image = source.convert("RGB")
                original_width, original_height = image.size
            image.thumbnail((CANVAS_WIDTH, CANVAS_HEIGHT), Image.Resampling.LANCZOS)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Could not open image", str(exc))
            return

        self._photo = ImageTk.PhotoImage(image)
        canvas_width = max(self.canvas.winfo_width(), CANVAS_WIDTH)
        canvas_height = max(self.canvas.winfo_height(), CANVAS_HEIGHT)
        x = (canvas_width - image.width) / 2
        y = (canvas_height - image.height) / 2
        if self._canvas_image_id is None:
            self._canvas_image_id = self.canvas.create_image(
                x,
                y,
                image=self._photo,
                anchor="nw",
            )
        else:
            self.canvas.coords(self._canvas_image_id, x, y)
            self.canvas.itemconfigure(self._canvas_image_id, image=self._photo)
        self._image_draw_origin = (x, y)
        self._image_draw_scale = image.width / original_width
        self._clear_overlay()
        self.playwright_button.configure(state="disabled")
        self.close_browser_button.configure(state="disabled")
        self.status.set(f"Loaded {path.name}. Analyze to get detection coordinates.")

    def _start_analysis(self) -> None:
        path = Path(self.image_path.get()).expanduser()
        instruction = self.instruction.get().strip()
        if not path.is_file():
            messagebox.showerror("Image required", "Choose an existing image file.")
            return
        if not instruction:
            messagebox.showerror("Instruction required", "Enter an object description.")
            return

        self.analyze_button.configure(state="disabled")
        self.move_button.configure(state="disabled")
        self.playwright_button.configure(
            state="normal" if self._targets else "disabled"
        )
        self.playwright_button.configure(state="disabled")
        self.status.set("Analyzing image; the first model request may take a while...")
        worker = threading.Thread(
            target=self._analyze_worker,
            args=(path, instruction),
            daemon=True,
        )
        worker.start()

    def _analyze_worker(self, path: Path, instruction: str) -> None:
        try:
            response = analyze_image(
                path,
                instruction,
                base_url=self.api_url,
                timeout=self.timeout,
            )
        except (ClientError, OSError, ValueError) as exc:
            self.root.after(0, self._analysis_failed, str(exc))
            return
        self.root.after(0, self._analysis_succeeded, response, path)

    def _analysis_failed(self, error: str) -> None:
        self.analyze_button.configure(state="normal")
        self.status.set("Analysis failed.")
        messagebox.showerror("Analysis failed", error)

    def _analysis_succeeded(self, response, path: Path) -> None:
        self.analyze_button.configure(state="normal")
        self._response = response
        self._show_image(path)
        self._refresh_targets()
        self.status.set(
            f"{len(response.detections)} detections; "
            f"{response.image_width} x {response.image_height} image pixels."
        )

    def _refresh_targets(self) -> None:
        if self._response is None:
            return
        self._targets = _targets_from_response(
            self._response,
            self.show_candidates.get(),
        )
        self.target_list.delete(0, tk.END)
        for index, target in enumerate(self._targets, start=1):
            x, y = target.center
            category = "candidate" if target.is_candidate else "detection"
            self.target_list.insert(
                tk.END,
                f"{index}. {category}: {target.label} ({target.confidence:.3f})",
            )
            self.target_list.insert(
                tk.END,
                f"   box=({target.bbox.x1:.1f}, {target.bbox.y1:.1f}, "
                f"{target.bbox.x2:.1f}, {target.bbox.y2:.1f})",
            )
            self.target_list.insert(
                tk.END,
                f"   center x={x:.1f}, y={y:.1f} image px",
            )
            self.target_list.insert(tk.END, "")

        self._draw_boxes()
        self.move_button.configure(state="disabled")
        self.coordinate_text.set(
            "Select a detection to see its center (x, y)."
            if self._targets
            else "No detections returned. Try a more specific instruction."
        )

    def _selection_changed(self, _event=None) -> None:
        selection = self.target_list.curselection()
        if not selection:
            return
        target_index = selection[0] // 4
        if target_index >= len(self._targets):
            return
        target = self._targets[target_index]
        x, y = target.center
        self.coordinate_text.set(
            f"{target.label}\n"
            f"confidence: {target.confidence:.3f}\n"
            f"image center: x={x:.1f}, y={y:.1f} pixels\n"
            f"box: ({target.bbox.x1:.1f}, {target.bbox.y1:.1f}, "
            f"{target.bbox.x2:.1f}, {target.bbox.y2:.1f})"
        )
        self.move_button.configure(state="normal")
        self.playwright_button.configure(state="normal")
        self._draw_boxes(selected_index=target_index)

    def _draw_boxes(self, selected_index: int | None = None) -> None:
        self._clear_boxes()
        if self._response is None:
            return
        image_x, image_y = self._image_draw_origin
        scale = self._image_draw_scale
        for index, target in enumerate(self._targets):
            color = "#fbbf24" if target.is_candidate else "#22c55e"
            width = 4 if index == selected_index else 2
            box = target.bbox
            self._box_ids.append(
                self.canvas.create_rectangle(
                    image_x + box.x1 * scale,
                    image_y + box.y1 * scale,
                    image_x + box.x2 * scale,
                    image_y + box.y2 * scale,
                    outline=color,
                    width=width,
                )
            )

    def _move_preview_marker(self) -> None:
        selection = self.target_list.curselection()
        if not selection:
            return
        target_index = selection[0] // 4
        if target_index >= len(self._targets):
            return
        target = self._targets[target_index]
        x, y = target.center
        canvas_x, canvas_y = image_to_canvas_point(
            x,
            y,
            self._response.image_width,
            self._response.image_height,
            self._response.image_width,
            self._response.image_height,
        )
        canvas_x = self._image_draw_origin[0] + canvas_x * self._image_draw_scale
        canvas_y = self._image_draw_origin[1] + canvas_y * self._image_draw_scale
        self._clear_marker()
        radius = 9
        self._marker_ids.extend(
            [
                self.canvas.create_oval(
                    canvas_x - radius,
                    canvas_y - radius,
                    canvas_x + radius,
                    canvas_y + radius,
                    outline="#ef4444",
                    width=3,
                ),
                self.canvas.create_line(
                    canvas_x - radius - 5,
                    canvas_y,
                    canvas_x + radius + 5,
                    canvas_y,
                    fill="#ef4444",
                    width=2,
                ),
                self.canvas.create_line(
                    canvas_x,
                    canvas_y - radius - 5,
                    canvas_x,
                    canvas_y + radius + 5,
                    fill="#ef4444",
                    width=2,
                ),
            ]
        )
        self.coordinate_text.set(
            f"{target.label}\n"
            f"image center: x={x:.1f}, y={y:.1f} pixels\n"
            "Preview marker moved; desktop cursor unchanged."
        )

    def _start_playwright_preview(self) -> None:
        if self._response is None or not self._targets:
            return
        try:
            self._playwright_preview.start(
                Path(self.image_path.get()).expanduser(),
                self._response.image_width,
                self._response.image_height,
                [(target.label, target.bbox) for target in self._targets],
            )
        except (OSError, RuntimeError, ValueError) as exc:
            messagebox.showerror("Could not start Playwright", str(exc))
            return
        self.playwright_button.configure(state="disabled")
        self.close_browser_button.configure(state="normal")
        self.status.set(
            f"Starting Playwright sequence for {len(self._targets)} coordinates..."
        )

    def _close_playwright_preview(self) -> None:
        self._playwright_preview.stop()
        self.close_browser_button.configure(state="disabled")
        self.playwright_button.configure(state="disabled")
        self.status.set("Closing the Playwright preview...")

    def _set_playwright_status(self, status: str) -> None:
        try:
            self.root.after(0, self._apply_playwright_status, status)
        except tk.TclError:
            pass

    def _apply_playwright_status(self, status: str) -> None:
        self.status.set(status)
        if status.startswith(
            ("Playwright preview failed:", "Playwright preview closed.")
        ):
            self.playwright_button.configure(state="normal")
            self.close_browser_button.configure(state="disabled")

    def _on_close(self) -> None:
        self._playwright_preview.stop()
        self.root.destroy()

    def _clear_overlay(self) -> None:
        self._clear_boxes()
        self._clear_marker()

    def _clear_boxes(self) -> None:
        for item_id in self._box_ids:
            self.canvas.delete(item_id)
        self._box_ids.clear()

    def _clear_marker(self) -> None:
        for item_id in self._marker_ids:
            self.canvas.delete(item_id)
        self._marker_ids.clear()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preview image detections and map box centers to image x/y coordinates."
    )
    parser.add_argument("--image", type=Path, help="Image file to analyze.")
    parser.add_argument(
        "--instruction",
        default="a bicycle with handlebars and two wheels",
        help="Object description sent to the analysis API.",
    )
    parser.add_argument("--api-url", default=None, help="Analysis API base URL.")
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()

    root = tk.Tk()
    CoordinatePreviewApp(
        root,
        image_path=args.image,
        instruction=args.instruction,
        api_url=args.api_url,
        timeout=args.timeout,
    )
    root.mainloop()


if __name__ == "__main__":
    main()
