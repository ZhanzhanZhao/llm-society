"""3x3 orthogonal neighborhood. Copied from the verified map helper."""

import math


class Grid:
    VALID_VISIBILITY = ("all", "neighborhood", "own")

    def __init__(self, num_blocks):
        side = int(math.sqrt(num_blocks))
        if side * side != num_blocks:
            raise ValueError(f"num_blocks={num_blocks} is not a perfect square")
        self.num_blocks = num_blocks
        self.grid_side = side

    def ids(self):
        return [str(i) for i in range(self.num_blocks)]

    def neighbors(self, block_id):
        bid = int(block_id)
        row, col = divmod(bid, self.grid_side)
        out = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = row + dr, col + dc
            if 0 <= nr < self.grid_side and 0 <= nc < self.grid_side:
                out.append(str(nr * self.grid_side + nc))
        return out

    def visible(self, block_id, visibility):
        mode = (visibility or "all").lower()
        if mode not in self.VALID_VISIBILITY:
            raise ValueError(f"Unknown visibility {visibility}")
        own = str(block_id)
        if mode == "all":
            return set(self.ids())
        if mode == "own":
            return {own}
        return {own} | set(self.neighbors(own))
