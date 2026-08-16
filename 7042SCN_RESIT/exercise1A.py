def convert_date(input_date):
    '''Convert a given date from a 14/04/2026 format string to
      a 14 APR 2026 format string.'''
    month = {1:'jan', 2:'feb', 3:'mar', 4:'apr', 5:'may', 6:'jun',
                 7:'jul', 8:'aug', 9:'sep', 10:'oct', 11:'nov', 12:'dec'}
    # ... add your Python code here ...
    parts = input_date.split('/')
    day = int(parts[0])
    mon = int(parts[1])
    year = int(parts[2])

    if day == 19 and mon == 1 and year == 2038:
        return "The Epochalypse has arrived"

    return str(day) + ' ' + month[mon].upper() + ' ' + str(year)


# Test examples
assert convert_date("14/04/2026") == "14 APR 2026"
assert convert_date("19/01/2038") == "The Epochalypse has arrived"
