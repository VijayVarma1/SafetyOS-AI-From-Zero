from model.config import (
    DEBUG_CONFIG,
    DEVELOPMENT_CONFIG,
    SAFETYOS_1B_CONFIG,
    count_parameters,
)


def main():
    configs = [
        DEBUG_CONFIG,
        DEVELOPMENT_CONFIG,
        SAFETYOS_1B_CONFIG,
    ]

    for config in configs:
        parameters = count_parameters(config)

        print(
            f"{config.name}: "
            f"{parameters:,} parameters "
            f"({parameters / 1e9:.3f}B)"
        )

        assert config.d_model % config.n_heads == 0

    one_billion = count_parameters(
        SAFETYOS_1B_CONFIG
    )

    assert 0.8e9 <= one_billion <= 1.3e9

    print("1B ARCHITECTURE CONFIG TEST PASSED")


if __name__ == "__main__":
    main()