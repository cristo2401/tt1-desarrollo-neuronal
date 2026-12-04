"""Control de referencia que nunca altera el aprendizaje."""

from neurodev_phase3.regulation.controls import LearningControls, RegulatorObservation


class IdentityLearningRegulator:
    def update(self, _observation: RegulatorObservation) -> LearningControls:
        return LearningControls()
