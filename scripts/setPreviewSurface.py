from omni.usd import get_context
from pxr import UsdShade, Sdf, Usd

stage = get_context().get_stage()
prim = stage.GetPrimAtPath("/World/Robot")  # 改成你實際的路徑
if prim and prim.IsValid():
    mat_path = Sdf.Path("/World/Looks/robotMaterial")
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, mat_path.AppendChild("PreviewSurface"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set((0.8, 0.8, 0.8))
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)
    mat.CreateSurfaceOutput().ConnectToSource(shader, "surface")
    UsdShade.MaterialBindingAPI(prim).Bind(mat)
    # 匯出或 Save 根 layer（視是否為 anonymous stage）
    try:
        root_layer = stage.GetRootLayer()
        root_layer.Export("D:/code/Python/Isaac-GR00T/robot_with_mat.usda")
        print("Exported robot_with_mat.usda")
    except Exception:
        print("Could not export root layer; stage may be anonymous.")
else:
    print("Prim not found at /World/Robot")