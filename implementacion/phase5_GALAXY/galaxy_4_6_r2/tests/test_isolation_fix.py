from galaxy46r2.runtime_fix import smoke


def test_complete_spatial_factory_inside_minimal_sandbox():
    r = smoke()
    assert r['passed'] and r['bank'] == 512 and not r['scientific_data_used']
