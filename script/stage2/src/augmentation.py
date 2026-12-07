import albumentations as A


def build_train_augmentation(
    use_rgb_isonoise: bool = False,
    path: str = None,
    seed: int = 42,
):
    if path is None or path.lower() not in ['a', 'b']:
        raise ValueError(f"Invalid path: {path}. Must be 'a' or 'b'.")

    if path.lower() == 'a':
        path_b = False
    else:
        path_b = True

    # Noise depends on the actual image representation.
    if use_rgb_isonoise:
        sensor_noise = A.ISONoise(
            color_shift=(0.005, 0.02),
            intensity=(0.05, 0.15),
            p=0.15,
        )
    else:
        sensor_noise = A.GaussNoise(
            std_range=(0.04, 0.07),
            mean_range=(0.0, 0.0),
            per_channel=False,
            p=0.15,
        )

    # Path B gets more conservative occlusion and blur.
    blur_p = 0.10 if path_b else 0.2
    dropout_p = 0.10 if path_b else 0.2

    dropout = A.CoarseDropout(
        num_holes_range=(1, 2),
        hole_height_range=(0.01, 0.025),
        hole_width_range=(0.01, 0.025),
        fill="random_uniform", 
        p=dropout_p,
    )          

    transform = A.Compose([
        # Geometric          
        A.HorizontalFlip(p=0.5),

        # Illumination and color invariance
        A.RandomBrightnessContrast(
            brightness_limit=(-0.15, 0.15),
            contrast_limit=(-0.15, 0.15),
            p=0.40,
        ),

        # Camera degradation: choose one blur
        A.OneOf([
            A.MotionBlur(
                blur_limit=(3, 3),
                p=1.0,
            ),
            A.Defocus(
                radius=(2, 3),
                alias_blur=(0.1, 0.2),
                p=1.0,
            ),
        ], p=blur_p),

        # Sensor degradation
        sensor_noise,

        A.ToGray(
            num_output_channels=3,
            p=0.25,
        ),


        # Environmental occlusion
        dropout,
    ],
    seed=seed,
    )

    return transform
