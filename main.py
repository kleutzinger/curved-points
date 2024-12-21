import cv2
import numpy as np
import yaml
from scipy.interpolate import interp1d
import click
import os


def parse_curve(curve_points):
    return np.array([[p['x'], p['y']] for p in curve_points])


from scipy.interpolate import Akima1DInterpolator

def interpolate_curve(points, num=100):
    x, y = points[:, 0], points[:, 1]
    # Use Akima1DInterpolator for smooth and flexible interpolation
    interp_x = Akima1DInterpolator(np.linspace(0, 1, len(points)), x)
    interp_y = Akima1DInterpolator(np.linspace(0, 1, len(points)), y)
    t_new = np.linspace(0, 1, num)
    return np.stack([interp_x(t_new), interp_y(t_new)], axis=-1)


@click.command()
@click.option('--yaml_path', default='~/.local/share/love/curved-points/crt_points.yaml',
              help='Path to the YAML file containing curve points.')
@click.option('--image_path', default='pic.png',
              help='Path to the input image.')
@click.option('--output_path', default='output.png',
              help='Path to save the corrected output image.')
def main(yaml_path, image_path, output_path):
    # Expand user path
    yaml_path = os.path.expanduser(yaml_path)
    image_path = os.path.expanduser(image_path)
    output_path = os.path.expanduser(output_path)

    # Load the YAML data
    with open(yaml_path, 'r') as yaml_file:
        data = yaml.safe_load(yaml_file)

    # Load the image
    original_image = cv2.imread(image_path)
    if original_image is None:
        print(f"Error: Unable to load image at {image_path}")
        return
    h, w, _ = original_image.shape

    # Parse curves
    top_curve = parse_curve(data['top'])
    right_curve = parse_curve(data['right'])
    bottom_curve = parse_curve(data['bottom'])
    left_curve = parse_curve(data['left'])

    # Interpolate curves
    top_interp = interpolate_curve(top_curve, num=720)
    right_interp = interpolate_curve(right_curve, num=876)
    bottom_interp = interpolate_curve(bottom_curve, num=720)
    left_interp = interpolate_curve(left_curve, num=876)

    # Create the output grid
    output_width, output_height = 876, 720
    x_out, y_out = np.meshgrid(np.linspace(0, output_width - 1, output_width),
                               np.linspace(0, output_height - 1, output_height))

    # Map output grid to curved input space
    x_in = np.zeros_like(x_out, dtype=np.float32)
    y_in = np.zeros_like(y_out, dtype=np.float32)

    for i in range(output_height):
        # Interpolate along the vertical line at this row
        vertical_interp = interpolate_curve(
            np.array([left_interp[i], right_interp[i]])
        )
        x_in[i, :] = np.linspace(vertical_interp[0, 0], vertical_interp[-1, 0], output_width)
        y_in[i, :] = np.linspace(vertical_interp[0, 1], vertical_interp[-1, 1], output_width)

    # Use cv2.remap to warp the image
    warped_image = cv2.remap(original_image, x_in, y_in, interpolation=cv2.INTER_LINEAR)

    # Save or display the output
    cv2.imwrite(output_path, warped_image)
    print(f"Corrected image saved to {output_path}")


if __name__ == "__main__":
    main()
