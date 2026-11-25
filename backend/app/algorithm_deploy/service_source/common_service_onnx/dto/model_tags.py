# Model Tags
TAG_BLADE = "blade"
TAG_CRACK = "crack"
TAG_SYMBOLS = "symbols"
TAG_HZYW = "hzyw"
TAG_LIGHT_FLASH = "light_flash"

# Context Data Keys (shared across inferencers / response builders)
CTX_BLADE_IMG = TAG_BLADE
CTX_BLADE_DATAS = TAG_BLADE
CTX_BLADE_MASKS = "blade_masks"
CTX_BLADE_RATIO = "blade_ratio"
CTX_BLADE_MAIN_AXIS_ANGLES = "blade_main_axis_angles"
CTX_CRACK_DATAS = TAG_CRACK
CTX_HZYW_DATAS = TAG_HZYW
CTX_LIGHT_FLASH_ROI_GRAY = "light_flash_roi_gray"

# 预计算数据，避免 blade / crack 重复计算
CTX_BLADE_BOXES = "blade_boxes"           # list of (4,2) minAreaRect box per blade
CTX_BLADE_TOUCHES = "blade_touches"       # list of (touches_top, touches_left, touches_right)
CTX_BLADE_DEGENERATE = "blade_degenerate" # list of bool