import os
import cv2
import numpy as np
import yaml
import click
from scipy.interpolate import Akima1DInterpolator


def parse_curve(curve_data):
    """Parse a list of points into a numpy array."""
    return np.array([[point['x'], point['y']] for point in curve_data], dtype=np.float32)


def interpolate_curve(points, num=100):
    """Interpolate a curve using Akima1DInterpolator."""
    x, y = points[:, 0], points[:, 1]
    t = np.linspace(0, 1, len(points))
    interp_x = Akima1DInterpolator(t, x)
    interp_y = Akima1DInterpolator(t, y)
    t_new = np.linspace(0, 1, num)
    return np.stack([interp_x(t_new), interp_y(t_new)], axis=-1)


def map_curved_to_rectangular(top_curve, right_curve, bottom_curve, left_curve, corners, output_width, output_height):
    """Map points from a curved region to a rectangular grid, ensuring proper alignment of all edges."""
    # Include corners in the curves
    top_curve = np.vstack([corners['top_left'], top_curve, corners['top_right']])
    bottom_curve = np.vstack([corners['bottom_right'], bottom_curve[::-1], corners['bottom_left']])
    left_curve = np.vstack([corners['bottom_left'], left_curve[::-1], corners['top_left']])
    right_curve = np.vstack([corners['top_right'], right_curve, corners['bottom_right']])

    # Interpolate each curve
    top_interp = interpolate_curve(top_curve, num=output_width)
    bottom_interp = interpolate_curve(bottom_curve, num=output_width)
    left_interp = interpolate_curve(left_curve, num=output_height)
    right_interp = interpolate_curve(right_curve, num=output_height)

    # Create output grid
    x_out, y_out = np.meshgrid(np.linspace(0, output_width - 1, output_width),
                               np.linspace(0, output_height - 1, output_height))

    # Map output grid to curved input space
    x_in = np.zeros_like(x_out, dtype=np.float32)
    y_in = np.zeros_like(y_out, dtype=np.float32)

    for j in range(output_width):
        # Interpolate vertically for the current column between top and bottom
        top_boundary_x = top_interp[j, 0]
        bottom_boundary_x = bottom_interp[j, 0]
        top_boundary_y = top_interp[j, 1]
        bottom_boundary_y = bottom_interp[j, 1]

        # Interpolate along the column
        col_x = np.linspace(top_boundary_x, bottom_boundary_x, output_height)
        col_y = np.linspace(top_boundary_y, bottom_boundary_y, output_height)

        x_in[:, j] = col_x
        y_in[:, j] = col_y

    return x_in, y_in


@click.command()
@click.option('--yaml_path', default='~/.local/share/love/curved-points/crt_points.yaml',
              help='Path to the YAML file containing curve points.')
@click.option('--image_path', default='pic.png',
              help='Path to the input image.')
@click.option('--output_path', default='output.png',
              help='Path to save the corrected output image.')
def main(yaml_path, image_path, output_path):
    """Main function to correct the curved image."""
    # Expand user paths
    yaml_path = os.path.expanduser(yaml_path)
    image_path = os.path.expanduser(image_path)
    output_path = os.path.expanduser(output_path)

    # Load the YAML data
    with open(yaml_path, 'r') as yaml_file:
        data = yaml.safe_load(yaml_file)

    # Load the input image
    original_image = cv2.imread(image_path)
    if original_image is None:
        print(f"Error: Unable to load image at {image_path}")
        return
    h, w, _ = original_image.shape

    # Parse corners
    corners = {k: np.array([v['x'], v['y']]) for k, v in data['corners'].items()}

    # Parse curves
    top_curve = parse_curve(data['top'])
    right_curve = parse_curve(data['right'])
    bottom_curve = parse_curve(data['bottom'])
    left_curve = parse_curve(data['left'])

    # Output resolution
    output_width, output_height = 876, 720

    # Map curved space to rectangular space
    x_in, y_in = map_curved_to_rectangular(
        top_curve, right_curve, bottom_curve, left_curve, corners,
        output_width, output_height
    )

    # Use cv2.remap to warp the image
    x_in = x_in.astype(np.float32)
    y_in = y_in.astype(np.float32)
    warped_image = cv2.remap(original_image, x_in, y_in, interpolation=cv2.INTER_LINEAR)

    # Save or display the output
    cv2.imwrite(output_path, warped_image)
    print(f"Corrected image saved to {output_path}")


if __name__ == "__main__":
    main()
