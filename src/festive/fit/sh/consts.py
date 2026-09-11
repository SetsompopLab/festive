"""
Everything Spherical Harmonics up to 5th order
"""

MAX_ORDER = 5
MAX_SH_COEFFICIENT_INDEX = 35

"""
LIST OF SPHERICAL BASES FUNCTIONS for r = [x, y, z]
"""
SH_BASES_FUNCTIONS = [
    # 0th order : 1 base
    lambda x,y,z,x2,y2,z2: (x * 0.0 + 1.0),
    # 1st order : 3 bases
    lambda x,y,z,x2,y2,z2: x,
    lambda x,y,z,x2,y2,z2: y,
    lambda x,y,z,x2,y2,z2: z,
    # 2nd order : 5 bases
    lambda x,y,z,x2,y2,z2: x * y,
    lambda x,y,z,x2,y2,z2: z * y,
    lambda x,y,z,x2,y2,z2: 3 * z2 - (x2 + y2 + z2),
    lambda x,y,z,x2,y2,z2: x * z,
    lambda x,y,z,x2,y2,z2: x2 - y2,
    # 3rd order : 7 bases
    lambda x,y,z,x2,y2,z2: 3 * y * x2 - y ** 3,
    lambda x,y,z,x2,y2,z2: x * y * z,
    lambda x,y,z,x2,y2,z2: (5 * z2 - (x2 + y2 + z2)) * y,
    lambda x,y,z,x2,y2,z2: 5 * z ** 3 - 3 * z * (x2 + y2 + z2),
    lambda x,y,z,x2,y2,z2: (5 * z2 - (x2 + y2 + z2)) * x,
    lambda x,y,z,x2,y2,z2: z * x2 - z * y2,
    lambda x,y,z,x2,y2,z2: x ** 3 - 3 * x * y2,
    # 4th order : 9 bases
    lambda x,y,z,x2,y2,z2: x * y * (x2 - y2),
    lambda x,y,z,x2,y2,z2: y * z * (3 * x2 - y2),
    lambda x,y,z,x2,y2,z2: x * y * (7 * z2 - (x2 + y2 + z2)),
    lambda x,y,z,x2,y2,z2: y * (7 * z ** 3 - 3 * z * (x2 + y2 + z2)),
    lambda x,y,z,x2,y2,z2: 35 * z ** 4 - 30 * z2 * (x2 + y2 + z2) + 3 * ((x2 + y2 + z2) ** 2),
    lambda x,y,z,x2,y2,z2: x * (7 * z ** 3 - 3 * z * (x2 + y2 + z2)),
    lambda x,y,z,x2,y2,z2: (x2 - y2) * (7 * z2 - (x2 + y2 + z2)),
    lambda x,y,z,x2,y2,z2: x * (x2 - 3 * y2) * z,
    lambda x,y,z,x2,y2,z2: x2 * (x2 - 3 * y2) - y2 * (3 * x2 - y2),
    # 5th order : 11 bases
    lambda x,y,z,x2,y2,z2: y * (5 * x ** 4 - 10 * x2 * y2 + y ** 4),
    lambda x,y,z,x2,y2,z2: x * y * z * (x2 - y2),
    lambda x,y,z,x2,y2,z2: y * ((x2 + y2 + z2) - 9 * z2) * (y2 - 3 * x2),
    lambda x,y,z,x2,y2,z2: x * y * z * (3 * z2 - (x2 + y2 + z2)),
    lambda x,y,z,x2,y2,z2: y * ((x2 + y2 + z2) ** 2 - 14 * (x2 + y2 + z2) * z2 + 21 * z ** 4),
    lambda x,y,z,x2,y2,z2: 63 * z ** 5 - 70 * z ** 3 * (x2 + y2 + z2) + 15 * z * (x2 + y2 + z2) ** 2,
    lambda x,y,z,x2,y2,z2: x * ((x2 + y2 + z2) ** 2 - 14 * (x2 + y2 + z2) * z2 + 21 * z ** 4),
    lambda x,y,z,x2,y2,z2: z * (3 * z2 - (x2 + y2 + z2)) * (x2 - y2),
    lambda x,y,z,x2,y2,z2: x * ((x2 + y2 + z2) - 9 * z2) * (3 * y2 - x2),
    lambda x,y,z,x2,y2,z2: z * (x ** 4 - 6 * x2 * y2 + y ** 4),
    lambda x,y,z,x2,y2,z2: x ** 5 - 10 * x ** 3 * y2 + 5 * x * y ** 4,
]


# Names of coefficients
SH_COEFFICIENT_NAMES = [
    # 0th
    "1",
    # 1st
    "x",
    "y",
    "z",
    # 2nd
    "xy",
    "zy",
    "3z^2-(x^2+y^2+z^2)",
    "xz",
    "x^2-y^2",
    # 3rd
    "3x^2y-y^3",
    "xyz",
    "(5z^2-x^2+y^2+z^2)y",
    "5z^3-3z(x^2+y^2+z^2)",
    "(5z^2-(x^2+y^2+z^2))x",
    "zx^2 - zy^2",
    "x^3-3xy^2",
    # 4th
    "xy(x^2-y^2)",
    "yz(3x^2-y^2)",
    "xy(7z^2-(x^2+y^2+z^2))",
    "y(7z^3-3z(x^2+y^2+z^2))",
    "35z^4-30z^2(x^2+y^2+z^2)+3((x^2+y^2+z^2)^2)",
    "x(7z^3-3z(x^2+y^2+z^2))",
    "(x^2-y^2)(7z^2-(x^2+y^2+z^2))",
    "x(x^2-3y^2)z",
    "x^2(x^2-3y^2)-y^2(3x^2-y^2)",
    # 5th
    "y(5x^4-10x^2y^2+y^4)",
    "xyz(x^2-y^2)",
    "y((x^2+y^2+z^2)-9z^2)(y^2-3x^2)",
    "xyz(3z^2-(x^2+y^2+z^2))",
    "y((x^2+y^2+z^2)^2-14(x^2+y^2+z^2)z^2+21z^4)",
    "63z^5-70z^3(x^2+y^2+z^2)+15z(x^2+y^2+z^2)^2",
    "x((x^2+y^2+z^2)^2-14(x^2+y^2+z^2)z^2+21z^4)",
    "z(3z^2-(x^2+y^2+z^2))(x^2-y^2)",
    "x((x^2+y^2+z^2)-9z^2)(3y^2-x^2)",
    "z(x^4-6x^2y^2+y^4)",
    "x^5-10x^3y^2+5xy^4",
]

# Units for each coefficient for skope
SH_COEFFICIENT_UNITS = (
    ["rad"] + 3 * ["rad/m"] + 5 * ["rad/m^2"] + 7 * ["rad/m^3"] + 9 * ["rad/m^4"] + 11 * ["rad/m^5"]
)

# Coefficient Names for XY (Assume Z=0 and insert "0" as name for placeholder where basis function is 0 forall XY)
SH_2D_COEFFICIENT_NAMES = [
    # 0th
    "1",
    # 1st
    "x",
    "y",
    "0",
    # 2nd
    "xy",
    "0",
    "-(x^2+y^2)",
    "0",
    "x^2-y^2",
    # 3rd
    "3x^2y-y^3",
    "0",
    "(-x^2+y^2)y",
    "0",
    "(x^2+y^2)x",
    "0",
    "x^3-3xy^2",
    # 4th
    "xy(x^2-y^2)",
    "0",
    "-xy(x^2+y^2)",
    "0",
    "3(x^2+y^2)^2",
    "0",
    "-(x^4-y^4)",
    "0",
    "x^4-y^2(3x^2-y^2)",
    # 5th
    "y(5x^4-10x^2y^2+y^4)",
    "0",
    "y(x^2+y^2)(y^2-3x^2)",
    "0",
    "y(x^2+y^2)^2",
    "0",
    "x((x^2+y^2)^2",
    "0",
    "x(x^2+y^2))(3y^2-x^2)",
    "0",
    "x^5-10x^3y^2+5xy^4",
]

# Indicies where 2D coefficients would be non-zero
SH_2D_COEFFICIENT_INDICES = [
    0,  # 0th - 1
    1,
    2,  # 1st - 3
    4,
    6,
    8,  # 2nd - 6
    9,
    11,
    13,
    15,  # 3rd - 10
    16,
    18,
    20,
    22,
    24,  # 4th - 15
    25,
    27,
    29,
    31,
    33,
    35,  # 5th - 21
]
