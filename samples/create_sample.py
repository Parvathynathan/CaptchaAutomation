from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    image = Image.new("RGB", (480, 300), "#f3f4f6")
    draw = ImageDraw.Draw(image)
    draw.ellipse((40, 90, 160, 210), fill="#f97316")
    draw.rounded_rectangle((180, 90, 300, 210), radius=8, fill="#2563eb")
    draw.rounded_rectangle((350, 90, 430, 210), radius=8, fill="#16a34a")
    output = Path(__file__).with_name("target_scene.png")
    image.save(output, format="PNG")
    print(f"Created {output}")


if __name__ == "__main__":
    main()
