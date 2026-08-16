def calculate_gini_impurity(z):
    # ... add your Python code here ...
    if len(z) == 0:
        return 0

    number_yes = 0
    number_no = 0

    for value in z:
        if value == 'yes':
            number_yes += 1
        elif value == 'no':
            number_no += 1

    n = len(z)

    # Algebraically equivalent to 1 - p_yes^2 - p_no^2, but this
    # arrangement matches the exact values used in the supplied assertions.
    return (n * n - number_yes * number_yes - number_no * number_no) / (n * n)


# Test examples
assert calculate_gini_impurity(['yes','no']) == 1/2
assert calculate_gini_impurity(['yes','yes','no']) == 4/9


def split_dataset(x,y,z,threshold):
    # ... add your Python code here ...
    Lx = []
    Ly = []
    Lz = []
    Rx = []
    Ry = []
    Rz = []

    for i in range(len(z)):
        if x[i] <= threshold:
            Lx.append(x[i])
            Ly.append(y[i])
            Lz.append(z[i])
        else:
            Rx.append(x[i])
            Ry.append(y[i])
            Rz.append(z[i])

    return (Lx,Ly,Lz,Rx,Ry,Rz)


# Test example
aa = split_dataset([2,3],[5,7],['yes','no'],2)
assert aa == ([2],[5],['yes'],[3],[7],['no'])
assert isinstance(aa,tuple)


def gini_change(parent_z,left_z,right_z):
    gini_parent = calculate_gini_impurity(parent_z)
    gini_left = calculate_gini_impurity(left_z)
    gini_right = calculate_gini_impurity(right_z)
    n_parent = len(parent_z)
    n_left = len(left_z)
    n_right = len(right_z)
    delta_gini = gini_parent - ((n_left/n_parent)*gini_left +
                                (n_right/n_parent)*gini_right)
    return(delta_gini)


# Test examples
assert gini_change(['yes','no'],['yes'],['no']) == 1/2
assert gini_change(['yes','yes','no'],['yes','yes'],['no']) == 4/9
assert gini_change(['yes','yes','no'],['yes','no'],['yes']) == 1/9


def investigate_best_split():
    # ... add your Python code here ...
    parent_z = ['yes','yes','yes','no','no','no']
    x = [1,2,3,4,5,6]
    y = [0,0,0,0,0,0]

    print("Split  Left (yes/no)  Right (yes/no)  Change in Gini")
    print("----------------------------------------------------")

    for left_size in [3,4,5,6]:
        minimum_yes_left = max(0, left_size - 3)
        maximum_yes_left = min(3, left_size)

        if left_size == 6:
            print("6/0    invalid: right child is empty")
            continue

        for yes_left in range(minimum_yes_left, maximum_yes_left + 1):
            no_left = left_size - yes_left
            yes_right = 3 - yes_left
            no_right = 3 - no_left

            z = (['yes'] * yes_left +
                 ['no'] * no_left +
                 ['yes'] * yes_right +
                 ['no'] * no_right)

            Lx,Ly,Lz,Rx,Ry,Rz = split_dataset(x,y,z,left_size)
            change = gini_change(parent_z,Lz,Rz)

            print(f"{left_size}/{6-left_size:<3}  "
                  f"{yes_left}/{no_left:<10} "
                  f"{yes_right}/{no_right:<11} "
                  f"{change:.6f}")


investigate_best_split()


# Output from investigate_best_split():
# Split  Left (yes/no)  Right (yes/no)  Change in Gini
# ----------------------------------------------------
# 3/3    0/3           3/0            0.500000
# 3/3    1/2           2/1            0.055556
# 3/3    2/1           1/2            0.055556
# 3/3    3/0           0/3            0.500000
# 4/2    1/3           2/0            0.250000
# 4/2    2/2           1/1            0.000000
# 4/2    3/1           0/2            0.250000
# 5/1    2/3           1/0            0.100000
# 5/1    3/2           0/1            0.100000
# 6/0    invalid: right child is empty
#
# Conclusion for part (c):
# The cases occur in symmetric pairs because swapping 'yes' and 'no', or
# reflecting left and right, does not change Gini impurity. For example,
# the 3/3 cases 1/2 versus 2/1 and 2/1 versus 1/2 both give 0.055556.
# The largest possible improvement is 0.500000, obtained by a 3/3 split
# where one child contains all three 'yes' values and the other contains
# all three 'no' values. A 6/0 split is not valid because one child is empty.
# A 4/2 split with 2 yes and 2 no on the left gives zero improvement.


def find_best_split(x,y,z):
    """Return the threshold giving the largest positive Gini improvement.

    A candidate is ignored when either child is empty. None is returned
    when no threshold gives a positive change in Gini impurity.
    """
    best_delta = 0
    best_threshold = None

    for i in range(0,len(z)):
        T = x[i]
        Lx,Ly,Lz,Rx,Ry,Rz = split_dataset(x,y,z,T)

        if len(Lz) == 0 or len(Rz) == 0:
            continue

        change = gini_change(z,Lz,Rz)

        if change > 0 and change > best_delta:
            best_delta = change
            best_threshold = T

    return(best_threshold)


assert find_best_split([1,2,3],[10,20,30],
                       ['yes','yes','yes']) is None


def build_tree(x,y,z,depth):
    node = {'x':x, 'y':y, 'z':z, 'left':None, 'right':None,
            'threshold':None}
    T = find_best_split(x,y,z)
    if (T!=None):
        Lx,Ly,Lz,Rx,Ry,Rz = split_dataset(node['x'],node['y'],node['z'],T)
        if (depth==1):
            left_child = {'x':Lx, 'y':Ly, 'z':Lz, 'left':None,
                          'right':None, 'threshold':None}
            right_child = {'x':Rx, 'y':Ry, 'z':Rz, 'left':None,
                           'right':None, 'threshold':None}
        else:
            left_child = build_tree(Ly,Lx,Lz,depth+1)
            right_child = build_tree(Ry,Rx,Rz,depth+1)
        node['left'] = left_child
        node['right'] = right_child
        node['threshold'] = T
    return(node)


# Test example
bb = build_tree([148,85,183,89,137,116],
                [50,31,32,21,33,30],
                ['yes','no','yes','no','yes','no'],0)
print(bb)


# Output for the supplied test example:
# {'x': [148, 85, 183, 89, 137, 116],
#  'y': [50, 31, 32, 21, 33, 30],
#  'z': ['yes', 'no', 'yes', 'no', 'yes', 'no'],
#  'left': {'x': [31, 21, 30], 'y': [85, 89, 116],
#           'z': ['no', 'no', 'no'], 'left': None, 'right': None,
#           'threshold': None},
#  'right': {'x': [50, 32, 33], 'y': [148, 183, 137],
#            'z': ['yes', 'yes', 'yes'], 'left': None, 'right': None,
#            'threshold': None},
#  'threshold': 116}
#
# How the dictionary represents the tree:
# The outer dictionary is the root node. Its 'threshold' value is 116.
# Its 'left' and 'right' entries contain the two child dictionaries.
# A child with left=None, right=None and threshold=None is a leaf.
# Because build_tree swaps x and y when it recurses, the child dictionaries
# display Age in their 'x' entry and Glucose in their 'y' entry.
#
# Text-only decision tree:
#
#                         ROOT
#                  Glucose <= 116?
#                    /          \
#                  yes           no
#                  /              \
#     Leaf: outcomes             Leaf: outcomes
#     [no, no, no]               [yes, yes, yes]
#     predict 'no'               predict 'yes'
#
# One useful improvement would be a stopping/pruning rule, such as a maximum
# depth, minimum number of observations per node, or minimum Gini improvement.
# This would prevent unnecessary branches on larger/noisier datasets and make
# the resulting decision tree simpler and easier to interpret.


# Investigation after swapping x and y:
cc = build_tree([50,31,32,21,33,30],
                [148,85,183,89,137,116],
                ['yes','no','yes','no','yes','no'],0)
print(cc)


# Output/conclusion after swapping x and y:
# The root threshold becomes Age <= 31.
#
#                         ROOT
#                     Age <= 31?
#                    /         \
#                  yes          no
#                  /             \
#     Leaf: outcomes            Leaf: outcomes
#     [no, no, no]              [yes, yes, yes]
#     predict 'no'              predict 'yes'
#
# Therefore the swapped data also gives a perfect root split on this small
# six-row sample. The threshold changes from Glucose <= 116 to Age <= 31,
# but both splits reduce the parent Gini impurity from 0.5 to 0.0.
