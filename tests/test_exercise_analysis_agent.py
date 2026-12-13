from medical_assistant.qa import MedicalQAAgent


EXERCISE_PAYLOAD = {
    "syncedAt": "2026-07-17 21:51",
    "today": {
        "steps": 3091,
        "distanceMeters": 3190,
        "climbedMeters": 0,
        "altitudeMeters": 84,
        "calories": 93,
        "moderateHighIntensityMinutes": 7,
        "activeHours": 0,
        "dailyActivityMinutes": 0,
        "workoutRecords": 0,
    },
    "history": [
        {
            "date": "2026-07-17",
            "steps": 3091,
            "distanceMeters": 3190,
            "calories": 93,
        }
    ],
    "workouts": [],
}


class DisabledLLM:
    enabled = False


class RecordingLLM:
    enabled = True

    def __init__(self) -> None:
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return "### 本次概览\n已分析。\n\n### 趋势观察\n记录不足。\n\n### 行动建议\n保持记录。"


def test_exercise_analysis_has_data_only_local_fallback():
    result = MedicalQAAgent(llm_client=DisabledLLM()).analyze_exercise_data(EXERCISE_PAYLOAD)

    assert "3,091 步" in result
    assert "3.19 km" in result
    assert "当前只有 1 个同步日" in result
    assert "不包含心率、睡眠、压力" in result


def test_exercise_analysis_uses_dedicated_agent_prompt():
    llm = RecordingLLM()
    result = MedicalQAAgent(llm_client=llm).analyze_exercise_data(EXERCISE_PAYLOAD)

    assert result.startswith("### 本次概览")
    assert len(llm.calls) == 1
    assert "运动数据分析 Agent" in llm.calls[0]["system_prompt"]
    assert "3091" in llm.calls[0]["user_prompt"]
    assert "不得推断心率、睡眠" in llm.calls[0]["system_prompt"]
