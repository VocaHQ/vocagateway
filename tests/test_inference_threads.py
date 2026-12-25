"""Thread-count policy shared by every CPU inference engine."""

from __future__ import annotations

import pytest

from app import system

# Some hypervisors report an identical topology line for every vCPU.
CPUINFO_DEGENERATE_TOPOLOGY = "".join(
    f"processor\t: {index}\nphysical id\t: 0\ncore id\t\t: 0\n" for index in range(16)
)
CPUINFO_TWO_CORES_FOUR_THREADS = """\
processor\t: 0
physical id\t: 0
core id\t\t: 0
processor\t: 1
physical id\t: 0
core id\t\t: 1
processor\t: 2
physical id\t: 0
core id\t\t: 0
processor\t: 3
physical id\t: 0
core id\t\t: 1
"""


def test_an_explicit_operator_choice_wins() -> None:
    assert system.inference_thread_count(3) == 3


def test_threads_are_capped_so_synchronisation_does_not_dominate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(system.os, "cpu_count", lambda: 128)
    monkeypatch.setattr(system._CpuSets, "physical_cpu_count", classmethod(lambda cls, _: 64))
    monkeypatch.setattr(system._CpuSets, "effective_cpu_count", classmethod(lambda cls, _: 64.0))

    assert system.inference_thread_count() == system.MAXIMUM_INFERENCE_THREADS


def test_a_container_quota_holds_the_count_down(monkeypatch: pytest.MonkeyPatch) -> None:
    """`os.cpu_count()` reports the host's cores, not the cgroup's share."""
    monkeypatch.setattr(system.os, "cpu_count", lambda: 64)
    monkeypatch.setattr(system._CpuSets, "physical_cpu_count", classmethod(lambda cls, _: 32))
    monkeypatch.setattr(system._CpuSets, "effective_cpu_count", classmethod(lambda cls, _: 2.0))

    assert system.inference_thread_count() == 2


def test_at_least_one_thread_is_always_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(system.os, "cpu_count", lambda: 1)
    monkeypatch.setattr(system._CpuSets, "physical_cpu_count", classmethod(lambda cls, _: 0))
    monkeypatch.setattr(system._CpuSets, "effective_cpu_count", classmethod(lambda cls, _: 0.4))

    assert system.inference_thread_count() == 1


def test_hyperthread_siblings_are_not_counted_as_cores() -> None:
    cores = system._CpuSets._cpuinfo_cores(CPUINFO_TWO_CORES_FOUR_THREADS)

    assert len(cores) == 2


@pytest.mark.parametrize("cpuinfo", ["", "processor\t: 0\n"])
def test_a_cpuinfo_without_core_ids_falls_back_to_the_logical_count(
    cpuinfo: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A kernel that reports no topology must not leave the engine single-threaded."""
    assert system._CpuSets._cpuinfo_cores(cpuinfo) == set()

    monkeypatch.setattr(
        system.Path,
        "read_text",
        lambda self, **keywords: cpuinfo,  # noqa: ARG005
    )
    assert system._CpuSets._linux_physical_cpus(6) == 6


def test_an_unreadable_cpuinfo_falls_back_to_the_logical_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unreadable(self: object, **keywords: object) -> str:
        raise OSError("no /proc")

    monkeypatch.setattr(system.Path, "read_text", unreadable)
    assert system._CpuSets._linux_physical_cpus(6) == 6


def test_a_degenerate_hypervisor_topology_does_not_go_single_threaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One reported core for sixteen vCPUs is a bogus topology, not a 1-core host.

    Trusting it would run every engine single-threaded — a several-fold
    regression against simply counting logical CPUs — with no diagnostic.
    """
    assert len(system._CpuSets._cpuinfo_cores(CPUINFO_DEGENERATE_TOPOLOGY)) == 1

    monkeypatch.setattr(
        system.Path,
        "read_text",
        lambda self, **keywords: CPUINFO_DEGENERATE_TOPOLOGY,  # noqa: ARG005
    )
    assert system._CpuSets._linux_physical_cpus(16) == 8


def test_a_believable_topology_is_still_trusted(monkeypatch: pytest.MonkeyPatch) -> None:
    """The floor must not undo the point of counting cores at all."""
    monkeypatch.setattr(
        system.Path,
        "read_text",
        lambda self, **keywords: CPUINFO_TWO_CORES_FOUR_THREADS,  # noqa: ARG005
    )
    assert system._CpuSets._linux_physical_cpus(4) == 2


def test_a_processor_block_without_a_package_does_not_inherit_the_previous_one() -> None:
    mixed = "processor\t: 0\nphysical id\t: 0\ncore id\t\t: 0\nprocessor\t: 1\ncore id\t\t: 0\n"

    assert system._CpuSets._cpuinfo_cores(mixed) == {("0", "0"), ("", "0")}


CPUINFO_RASPBERRY_PI = "".join(
    f"processor\t: {index}\nCPU implementer\t: 0x41\nCPU part\t: 0xd0b\n\n" for index in range(4)
)


def _host(monkeypatch: pytest.MonkeyPatch, cpuinfo: str) -> None:
    monkeypatch.setattr(system._CpuSets, "inference_threads", classmethod(lambda cls, _: 4))
    monkeypatch.setattr(
        system.Path,
        "read_text",
        lambda self, **keywords: cpuinfo,  # noqa: ARG005
    )


def test_onnx_leaves_cores_idle_on_a_board_short_of_memory_bandwidth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host(monkeypatch, CPUINFO_RASPBERRY_PI)

    assert system.onnx_thread_count() == system.CORTEX_A76_ONNX_THREADS


@pytest.mark.parametrize(
    "cpuinfo",
    [
        CPUINFO_TWO_CORES_FOUR_THREADS,
        "CPU part\t: 0xd40\n",
        "CPU part\t: 0xd0b\nCPU part\t: 0xd05\n",
    ],
    ids=["x86", "neoverse", "mixed-cores"],
)
def test_onnx_uses_the_shared_policy_on_every_other_cpu(
    cpuinfo: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _host(monkeypatch, cpuinfo)

    assert system.onnx_thread_count() == 4


def test_an_operator_can_still_give_onnx_every_core(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        system.Path,
        "read_text",
        lambda self, **keywords: CPUINFO_RASPBERRY_PI,  # noqa: ARG005
    )

    assert system.onnx_thread_count(4) == 4
