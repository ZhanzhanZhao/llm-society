import math
from typing import List, Set


class Map:
    """
    Simplified Grid Map for Schelling Model.
    Blocks are laid out in a square grid (e.g. 9 blocks -> 3x3),
    indexed row-major: 0 1 2 / 3 4 5 / 6 7 8.
    """

    VALID_VISIBILITY = ("all", "neighborhood", "own")

    def __init__(self, num_blocks: int, block_capacity: int):
        self.num_blocks = num_blocks
        self.block_capacity = block_capacity
        self.blocks = {str(i): {} for i in range(num_blocks)}
        side = int(math.sqrt(num_blocks))
        if side * side != num_blocks:
            raise ValueError(f"num_blocks={num_blocks} is not a perfect square; grid neighbors require a square map.")
        self.grid_side = side

    def get_block_ids(self) -> list:
        return list(self.blocks.keys())

    def get_coords(self, block_id) -> tuple:
        bid = int(block_id)
        return divmod(bid, self.grid_side)

    def get_neighbors(self, block_id) -> List[str]:
        """Orthogonal (up/down/left/right) neighbors, no wrap-around."""
        r, c = self.get_coords(block_id)
        out = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.grid_side and 0 <= nc < self.grid_side:
                out.append(str(nr * self.grid_side + nc))
        return out

    def get_visible_blocks(self, block_id, visibility: str) -> Set[str]:
        mode = (visibility or "all").lower()
        if mode not in self.VALID_VISIBILITY:
            raise ValueError(f"Unknown visibility '{visibility}'. Expected one of {self.VALID_VISIBILITY}.")
        own = str(block_id)
        if mode == "all":
            return set(self.get_block_ids())
        if mode == "own":
            return {own}
        return {own} | set(self.get_neighbors(own))
