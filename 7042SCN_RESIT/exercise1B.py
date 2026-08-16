def max_digit(input_number):
    # ... add your Python code here ...
    largest = 0

    while input_number > 0:
        digit = input_number % 10

        if digit > largest:
            largest = digit

        input_number = input_number // 10

    return largest


# Test example
assert max_digit(43521)==5
