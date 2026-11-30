"""Fixed-spacing cable discretization."""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

SPACING = 'spacing_020_v1'
REFERENCE_SPACING = .02


def segment_count(length: float) -> int:
    if not math.isfinite(length) or length <= 0:
        raise ValueError('cable length must be positive and finite')
    return max(3, int(math.floor(length / REFERENCE_SPACING + .5)))


def near_neighbor_gap(length: float, count: int, radius: float) -> int:
    # In a straight chain the distance between capsule axes at index gap g is
    # (g-1)*ds. Exclude exactly the material neighbors that overlap at rest.
    return min(count - 1, int(math.ceil(2 * radius / (length / count))))


def spaced_cable_xml(xml: str, length: float) -> str:
    root = ET.fromstring(xml)
    cable = root.find(".//composite[@prefix='cable']")
    if cable is None:
        raise ValueError('spacing model requires the canonical cable composite')
    count = segment_count(length)
    cable.set('count', f'{count + 1} 1 1')
    cable.set('size', str(length))
    geom = cable.find('geom')
    radius = float(geom.get('size').split()[0])
    ds = length / count
    # Preserve the original 0.8m cable's effective mass per unit length.
    # Capsule endcaps otherwise make mass depend on rounding the segment count.
    area = math.pi * radius**2
    caps = 4 / 3 * math.pi * radius**3
    correction = (area + caps / REFERENCE_SPACING) * ds / (area * ds + caps)
    geom.set('density', str(float(geom.get('density')) * correction))
    # Joint relative angular velocity is curvature_rate*ds. c_joint*ds must
    # remain constant for the same distributed angular dissipation.
    joint = cable.find('joint')
    joint.set('damping', str(float(joint.get('damping')) * REFERENCE_SPACING / ds))
    contact = root.find('contact')
    for pair in list(contact.findall('pair')):
        geom1, geom2 = pair.get('geom1', ''), pair.get('geom2', '')
        if ((geom1 == 'table' and geom2.startswith('cableG') and geom2[6:].isdigit())
                or (geom2 == 'table' and geom1.startswith('cableG') and geom1[6:].isdigit())):
            contact.remove(pair)
    for i in range(count):
        ET.SubElement(contact, 'pair', geom1='table', geom2=f'cableG{i}',
                      friction='0.12 0.12 0.003 0.0001 0.0001')

    def body(index):
        return 'cableB_first' if index == 0 else ('cableB_last' if index == count - 1 else f'cableB_{index}')

    for i in range(count):
        for gap in range(2, near_neighbor_gap(length, count, radius) + 1):
            if i + gap < count:
                ET.SubElement(contact, 'exclude', body1=body(i), body2=body(i + gap))
    return ET.tostring(root, encoding='unicode')
