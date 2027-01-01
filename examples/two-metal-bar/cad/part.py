from build123d import Align, Box, Compound, Pos
half = Box(100, 20, 10, align=(Align.MIN, Align.MIN, Align.MIN))
part = Compound([half, Pos(100, 0, 0) * half])
