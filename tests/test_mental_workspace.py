from hvwe import RightHemisphere

def test_universal_voxel_so3_staircase_sofa_turn_and_low_ceiling_block():
    """Единый VoxelAssemblySolver в грубой сетке ('на глаз', шаг 16 см) сам находит 3D-разворот дивана 1.95x0.75x0.70 м
    на лестничной площадке 180° при потолке 2.55 м (через постановку вертикально!), и сам видит клин при низком потолке 1.85 м!"""
    brain = RightHemisphere()
    sofa_sz = (1.95, 0.75, 0.70)

    route_high_ceil = [
        {"name": "1F_door", "kind": "straight", "width_m": 0.82, "ceiling_m": 2.10},
        {"name": "2F_u_turn_180", "kind": "u_landing_180", "width_m": 0.96, "landing_depth_m": 1.05, "ceiling_m": 2.55},
    ]
    ok_res = brain.imagine_route(route_high_ceil, cargo_size=sofa_sz, voxel_step_m=0.16)
    assert ok_res["feasible"] is True
    # Проверяем, что на развороте 180° воксельный планировщик реально нашёл серию 3D-поворотов (rotations > 0)!
    assert ok_res["steps"][1]["rotations"] >= 2

    # Занижаем потолок на площадке до 1.85 м -> поставить диван 1.95 м вертикально больше нельзя, а горизонтально мешают перила!
    route_low_ceil = [
        {"name": "2F_low_ceiling_180", "kind": "u_landing_180", "width_m": 0.96, "landing_depth_m": 1.05, "ceiling_m": 1.85},
    ]
    jam_res = brain.imagine_route(route_low_ceil, cargo_size=sofa_sz, voxel_step_m=0.16)
    assert jam_res["feasible"] is False
    assert jam_res["bottlenecks"][0]["issue"] == "3D_GEOMETRY_BLOCKED"
    brain.close()

def test_nested_cabinet_in_car_trunk_and_icy_shop_route():
    """Один и тот же workspace решает укладку матрёшкой (коробка + мягкая сумка -> внутрь тумбы -> в багажник)
    и ловит обледенелый участок из PlacePhysics при мысленном походе в магазин."""
    brain = RightHemisphere()
    pack = brain.workspace.imagine_packing(
        container_whd=(1.00, 0.80, 0.90),  # багажник
        items=[
            {"name": "hollow_cabinet", "size": [0.95, 0.75, 0.85], "inner_cavity": [0.80, 0.65, 0.75]},
            {"name": "tool_box", "size": [0.50, 0.40, 0.40]},
            {"name": "soft_duffel_bag", "size": [0.45, 0.35, 0.35], "hardness": 0.2},
        ],
    )
    assert pack["fits_all"] is True and pack["used_nesting"] is True

    brain.physics_map.update((2, 0, 0, 0), "mu", mean=0.05, std=0.01, n=4)
    walk = brain.imagine_route([
        {"name": "hall", "space_id": 1, "width_m": 1.1},
        {"name": "icy_ramp", "space_id": 2, "width_m": 1.4, "slope_deg": 10.0},
    ])
    assert walk["feasible"] is False
    assert any(b["issue"] == "SLIPPERY_SURFACE" for b in walk["bottlenecks"])
    brain.close()
