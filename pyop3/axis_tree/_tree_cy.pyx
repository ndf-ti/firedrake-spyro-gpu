import numpy as np
import pyop3.dtypes

from petsctools cimport cpetsc
from petsctools.cpetsc cimport CHKERR


def set_section_dofs(
    section: cpetsc.PetscSection_py,
    sizes: np.ndarray,
    offsets: np.ndarray | None = None,
) -> None:
    """Set the number of DoFs, and optionally the offsets, of the points of a section.

    Parameters
    ----------
    section
        The section. Its chart must already be set. Point ``pStart + i`` of
        the chart gets ``sizes[i]`` DoFs, for each entry of ``sizes``.
    sizes
        The number of DoFs of each point, from the start of the chart.
    offsets
        The offset of each point, from the start of the chart. If it is
        given, it must have the same length as ``sizes``.
    """
    cdef:
        cpetsc.PetscInt p_start_c, i_c
        const cpetsc.PetscInt[:] sizes_c
        const cpetsc.PetscInt[:] offsets_c

    p_start, p_end = section.getChart()
    if len(sizes) > p_end - p_start:
        raise ValueError(
            f"Got {len(sizes)} sizes for a chart of {p_end - p_start} points"
        )
    if offsets is not None and len(offsets) != len(sizes):
        raise ValueError(
            f"Got {len(offsets)} offsets for {len(sizes)} sizes"
        )
    p_start_c = p_start
    sizes_c = np.asarray(sizes, dtype=pyop3.dtypes.IntType)
    for i_c in range(sizes_c.shape[0]):
        CHKERR(cpetsc.PetscSectionSetDof(section.sec, p_start_c + i_c, sizes_c[i_c]))
    if offsets is not None:
        offsets_c = np.asarray(offsets, dtype=pyop3.dtypes.IntType)
        for i_c in range(offsets_c.shape[0]):
            CHKERR(cpetsc.PetscSectionSetOffset(section.sec, p_start_c + i_c, offsets_c[i_c]))


def apply_constraints(section: cpetsc.PetscSection_py, sizes: np.ndarray, constrained: np.ndarray):
    assert False, "old code"
    cdef:
        cpetsc.PetscInt point
        cpetsc.PetscInt *constrained_idxs_c = NULL

    ptr = 0
    for point, num_dofs in enumerate(sizes):
        constrained_mask = constrained[ptr:ptr+num_dofs]
        num_constrained_dofs = sum(constrained_mask)
        section.setConstraintDof(point, num_constrained_dofs)
        ptr += num_dofs

    # needs to happen before setting constraint indices
    section.setUp()

    # preallocate work array
    CHKERR(cpetsc.PetscMalloc1(sizes.max(), &constrained_idxs_c))

    ptr = 0
    for point, num_dofs in enumerate(sizes):
        constrained_mask = constrained[ptr:ptr+num_dofs]

        constraint_index_ptr = 0
        for dof in range(num_dofs):
            if constrained_mask[dof]:
                constrained_idxs_c[constraint_index_ptr] = dof
                constraint_index_ptr += 1

        cpetsc.CHKERR(cpetsc.PetscSectionSetConstraintIndices(section.sec, point, constrained_idxs_c))
        ptr += num_dofs
