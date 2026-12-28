class Map:
    """
    Simplified Grid Map for Schelling Model.
    """
    def __init__(self, num_blocks: int, block_capacity: int):
        self.num_blocks = num_blocks
        self.block_capacity = block_capacity
        self.blocks = {str(i): {} for i in range(num_blocks)}

    def get_block_ids(self) -> list:
        return list(self.blocks.keys())