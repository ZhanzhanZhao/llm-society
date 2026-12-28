from typing import List, Dict, Optional


class ResidentAgent:
    """
    Resident Agent with Personality Profile.
    """

    def __init__(self, agent_id: str, residence: str, current_location: Optional[str] = None,
                 gender: str = "Unknown", personality: str = ""):
        self.agent_id = agent_id
        self.residence = residence
        # 如果提供了 current_location 则用，否则初始位置即为 residence
        self.current_location = current_location if current_location else residence

        # [新增] 存储 CSV 读取到的人格信息
        self.gender = gender
        self.personality = personality

        self.historical_trajectory = [(0, self.residence)]
        self.visited_locations = {self.residence: 1}

    def update_location(self, new_location: str, current_step: int):
        self.current_location = new_location
        self.historical_trajectory.append((current_step, new_location))
        self.visited_locations[new_location] = self.visited_locations.get(new_location, 0) + 1

    def get_attributes(self):
        return {
            "agent_id": self.agent_id,
            "gender": self.gender,
            "personality": self.personality,
            "current_location": self.current_location
        }