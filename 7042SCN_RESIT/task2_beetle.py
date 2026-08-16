
import random


def play_beetle(heads_required=1, seed=None):
    """Simulate one Beetle game and return the number of die rolls used.

    heads_required=1 gives the standard Beetle.
    heads_required=2 gives the mutant with one body and two complete heads.

    For the mutant, facial-part capacity grows with the number of heads that
    have actually been collected: each head can support two antennae, two
    eyes and one mouth. This keeps the dependency explicit rather than only
    changing a final total.
    """
    rng = random.Random(seed)

    beetle = {
        'body': 0,
        'head': 0,
        'antenna': 0,
        'eye': 0,
        'mouth': 0,
        'leg': 0
    }

    rolls = 0

    def complete():
        return (
            beetle['body'] == 1 and
            beetle['head'] == heads_required and
            beetle['antenna'] == 2 * heads_required and
            beetle['eye'] == 2 * heads_required and
            beetle['mouth'] == heads_required and
            beetle['leg'] == 6
        )

    while not complete():
        roll = rng.randint(1, 6)
        rolls += 1

        if roll == 1:
            if beetle['body'] == 0:
                beetle['body'] = 1

        elif roll == 2:
            if beetle['body'] == 1 and beetle['head'] < heads_required:
                beetle['head'] += 1

        elif roll == 3:
            # Two antennae are allowed for each head already collected.
            if beetle['head'] > 0 and beetle['antenna'] < 2 * beetle['head']:
                beetle['antenna'] += 1

        elif roll == 4:
            # Two eyes are allowed for each head already collected.
            if beetle['head'] > 0 and beetle['eye'] < 2 * beetle['head']:
                beetle['eye'] += 1

        elif roll == 5:
            # One mouth is allowed for each head already collected.
            if beetle['head'] > 0 and beetle['mouth'] < beetle['head']:
                beetle['mouth'] += 1

        elif roll == 6:
            if beetle['body'] == 1 and beetle['leg'] < 6:
                beetle['leg'] += 1

    return rolls


def simulation_summary(games=10000, heads_required=1, seed=42):
    """Run repeated independent games and return simple summary statistics."""
    results = []
    master = random.Random(seed)

    for _ in range(games):
        game_seed = master.randint(0, 10**9)
        results.append(play_beetle(heads_required=heads_required, seed=game_seed))

    mean_rolls = sum(results) / len(results)
    ordered = sorted(results)
    middle = len(ordered) // 2
    if len(ordered) % 2 == 0:
        median = (ordered[middle - 1] + ordered[middle]) / 2
    else:
        median = ordered[middle]

    return {
        'games': games,
        'mean': round(mean_rolls, 2),
        'median': median,
        'minimum': min(results),
        'maximum': max(results)
    }


if __name__ == '__main__':
    # Reproducibility and basic dependency tests
    assert play_beetle(seed=7) == play_beetle(seed=7)
    assert play_beetle(heads_required=2, seed=19) > 0

    standard = simulation_summary(games=10000, heads_required=1, seed=42)
    mutant = simulation_summary(games=10000, heads_required=2, seed=42)

    print('STANDARD BEETLE (10,000 simulations)')
    for key, value in standard.items():
        print(f'{key:>8}: {value}')

    print('\nMUTANT: ONE BODY + TWO COMPLETE HEADS (10,000 simulations)')
    for key, value in mutant.items():
        print(f'{key:>8}: {value}')

    print('\nMean extra rolls for mutant:', round(mutant['mean'] - standard['mean'], 2))
