from __future__ import annotations

from neurodev_phase5sol.primitives import PrimitiveLayout
from neurodev_phase5sol1.contracts import SkillABI
from neurodev_phase5sol1.skill_library import SkillLibrary

from neurodev_galaxy1.dsl import ProgramBudget
from neurodev_galaxy1.grammar import sample_population
from neurodev_galaxy1.templates import (
    ReferenceProgram,
    native_skill,
    reference_program,
    shuffled_program,
)


def test_reference_programs_are_parameter_matched_to_native_skills() -> None:
    library = SkillLibrary(SkillABI.reference())
    for kind in ReferenceProgram:
        program = reference_program(kind)
        program_parameters = program.validate().parameter_count
        native = library.modules_by_kind[native_skill(kind).value]
        native_parameters = sum(parameter.numel() for parameter in native.parameters())
        mismatch = abs(program_parameters - native_parameters) / native_parameters
        assert mismatch <= 0.01
        shuffled = shuffled_program(program)
        assert shuffled.validate().parameter_count == program_parameters
        assert shuffled.sha256() != program.sha256()


def test_grammar_generates_valid_diverse_bounded_populations() -> None:
    budget = ProgramBudget()
    total_unique = 0
    for layout in PrimitiveLayout:
        programs, audit = sample_population(layout, count=200, seed=71, budget=budget)
        assert len(programs) == 200
        assert audit.validation_failures == 0
        assert audit.unique_structures >= 30
        assert audit.maximum_parameters_observed <= budget.maximum_parameters
        total_unique += audit.unique_structures
    assert total_unique >= 100
