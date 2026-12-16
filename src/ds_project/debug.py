def calculate_mean(values: list[float]) -> float:
    if not values:
        raise ValueError("Values must not be empty")

    return sum(values) / len(values)


def main() -> None:
    values = [1.0, 2.0, 3.0]
    result = calculate_mean(values)
    print(f"Mean: {result}")


if __name__ == "__main__":
    main()
