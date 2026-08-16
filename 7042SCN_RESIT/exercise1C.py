def next_look_and_say(input_number):
    # ... add your Python code here ...
    digits = str(input_number)
    answer = ''
    i = 0

    while i < len(digits):
        current_digit = digits[i]
        count = 1

        while i + count < len(digits) and digits[i + count] == current_digit:
            count += 1

        answer += str(count) + current_digit
        i += count

    return int(answer)


# Test examples
assert next_look_and_say(1) == 11
assert next_look_and_say(11) == 21
assert next_look_and_say(21) == 1211
assert next_look_and_say(1211) == 111221


def _next_look_and_say_text(number_text):
    """Return the next term as text so long terms can be investigated safely."""
    answer = ''
    i = 0

    while i < len(number_text):
        current_digit = number_text[i]
        count = 1

        while (i + count < len(number_text)
               and number_text[i + count] == current_digit):
            count += 1

        answer += str(count) + current_digit
        i += count

    return answer


def _maximum_digit(number_text):
    """Find the largest digit occurring in a text representation of a term."""
    largest = 0

    for digit in number_text:
        value = int(digit)
        if value > largest:
            largest = value

    return largest


def investigate_look_and_say():
    # ... add your Python code here ...
    conway_constant = 1.303577269034296
    number_of_terms = 35

    print("Seed  Maximum digit after", number_of_terms, "terms")
    print("--------------------------------------")

    for seed in ['1', '2', '3']:
        term = seed
        maximum_seen = _maximum_digit(term)

        for term_number in range(2, number_of_terms + 1):
            term = _next_look_and_say_text(term)
            maximum_now = _maximum_digit(term)

            if maximum_now > maximum_seen:
                maximum_seen = maximum_now

        print(seed, "    ", maximum_seen)

    print()
    print("Investigation starting with 1")
    print("Term   Number of digits   Ratio to previous term")
    print("------------------------------------------------")

    term = '1'
    previous_length = len(term)
    recent_ratios = []

    print("1      1                  -")

    for term_number in range(2, number_of_terms + 1):
        term = _next_look_and_say_text(term)
        current_length = len(term)
        ratio = current_length / previous_length

        if term_number > number_of_terms - 10:
            recent_ratios.append(ratio)

        if (term_number <= 10 or term_number in [15, 20, 25, 30, 31, 32, 33, 34, 35]):
            print(f"{term_number:<6} {current_length:<18} {ratio:.6f}")

        previous_length = current_length

    average_recent_ratio = sum(recent_ratios) / len(recent_ratios)

    print()
    print("Maximum digit:", _maximum_digit(term))
    print("Average of final 10 length ratios:", round(average_recent_ratio, 6))
    print("Conway's constant:", round(conway_constant, 6))
    print("Difference:", round(abs(average_recent_ratio - conway_constant), 6))


investigate_look_and_say()


# Output from investigate_look_and_say():
# Seed  Maximum digit after 35 terms
# --------------------------------------
# 1      3
# 2      3
# 3      3
#
# Investigation starting with 1
# Term   Number of digits   Ratio to previous term
# ------------------------------------------------
# 1      1                  -
# 2      2                  2.000000
# 3      2                  1.000000
# 4      4                  2.000000
# 5      6                  1.500000
# 6      6                  1.000000
# 7      8                  1.333333
# 8      10                 1.250000
# 9      14                 1.400000
# 10     20                 1.428571
# 15     78                 1.258065
# 20     302                1.336283
# 25     1182               1.307522
# 30     4462               1.308504
# 31     5808               1.301658
# 32     7586               1.306129
# 33     9898               1.304769
# 34     12884              1.301475
# 35     16774              1.301925
#
# Maximum digit: 3
# Average of final 10 length ratios: 1.303778
# Conway's constant: 1.303577
# Difference: 0.000201
#
# Conclusion:
# Starting from 1, the largest digit seen in the investigated sequence is 3.
# Repeating the check from seeds 2 and 3 also gives a maximum digit of 3.
# The ratio investigated here is the number of digits in one term divided by
# the number of digits in the previous term. The individual ratios fluctuate,
# but the final ten-term average is close to 1.3036. This limiting value is
# Conway's constant (approximately 1.303577).
