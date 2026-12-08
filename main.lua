-- Read a file from any path (love.filesystem only sees the game and save dirs)
local function readFile(path, mode)
	local f = io.open(path, mode or "r")
	if not f then
		return nil
	end
	local content = f:read("*a")
	f:close()
	return content
end

-- Usage: love . [image.png] [points.yaml]
-- With a YAML path, Load/Export use that file instead of the LÖVE save dir.
function love.load(args)
	local imagePath, yamlPath
	for _, a in ipairs(args or {}) do
		if a:match("%.ya?ml$") then
			yamlPath = a
		elseif a:match("%.png$") or a:match("%.jpe?g$") then
			imagePath = a
		end
	end

	-- Initial state
	state = {
		image = nil,
		yamlPath = yamlPath,
		scale = 1.0,
		offsetX = 0,
		offsetY = 0,
		dragging = false,
		moving = nil, -- {list = ..., index = ...} while left-dragging a point
		lastX = 0,
		lastY = 0,
		corners = {},
		top = {},
		right = {},
		bottom = {},
		left = {},
		glares = {}, -- centers of glare spots to remove
		mode = "corners",
		panSpeed = 400, -- pixels per second
		buttons = {
			{ text = "Corners", mode = "corners", x = 0, w = 100 },
			{ text = "Top", mode = "top", x = 0, w = 100 },
			{ text = "Right", mode = "right", x = 0, w = 100 },
			{ text = "Bottom", mode = "bottom", x = 0, w = 100 },
			{ text = "Left", mode = "left", x = 0, w = 100 },
			{ text = "Glares", mode = "glares", x = 0, w = 100 },
			{ text = "Export", mode = "export", x = 0, w = 100 },
			{ text = "Load", mode = "load", x = 0, w = 100 },
		},
	}

	if imagePath then
		local data = readFile(imagePath, "rb")
		assert(data, "could not read image " .. imagePath)
		local fd = love.filesystem.newFileData(data, imagePath)
		state.image = love.graphics.newImage(love.image.newImageData(fd))
	else
		state.image = love.graphics.newImage("pic.png")
	end

	-- Fit the image in the window
	local ww, wh = love.graphics.getDimensions()
	local iw, ih = state.image:getDimensions()
	state.scale = math.min((ww - 130) / iw, wh / ih)
	state.offsetX = (ww - 130 - iw * state.scale) / 2
	state.offsetY = (wh - ih * state.scale) / 2

	if yamlPath then
		importYAML()
	end

	-- Position buttons on the right side
	local buttonY = 10
	for _, button in ipairs(state.buttons) do
		button.x = love.graphics.getWidth() - button.w - 10
		button.y = buttonY
		buttonY = buttonY + 30
	end
end

function love.update(dt)
	-- Handle keyboard panning
	if love.keyboard.isDown("left") then
		state.offsetX = state.offsetX + state.panSpeed * dt
	end
	if love.keyboard.isDown("right") then
		state.offsetX = state.offsetX - state.panSpeed * dt
	end
	if love.keyboard.isDown("up") then
		state.offsetY = state.offsetY + state.panSpeed * dt
	end
	if love.keyboard.isDown("down") then
		state.offsetY = state.offsetY - state.panSpeed * dt
	end
end

function love.wheelmoved(x, y)
	-- Zoom with mouse wheel
	local mouseX = love.mouse.getX()
	local mouseY = love.mouse.getY()

	-- Convert mouse position to world space before scaling
	local worldX = (mouseX - state.offsetX) / state.scale
	local worldY = (mouseY - state.offsetY) / state.scale

	-- Adjust scale
	if y > 0 then
		state.scale = state.scale * 1.1
	elseif y < 0 then
		state.scale = state.scale / 1.1
	end

	-- Adjust offset to keep mouse position steady
	state.offsetX = mouseX - (worldX * state.scale)
	state.offsetY = mouseY - (worldY * state.scale)
end

-- Helper function to find closest point within threshold
function findClosestPoint(worldX, worldY, points, threshold)
	local closestDist = threshold
	local closestIndex = nil

	for i, point in ipairs(points) do
		local dist = math.sqrt((point.x - worldX) ^ 2 + (point.y - worldY) ^ 2)
		if dist < closestDist then
			closestDist = dist
			closestIndex = i
		end
	end

	return closestIndex
end

function sortPoints()
	if #state.corners < 4 then
		return
	end

	-- Sort top points from left to right
	table.sort(state.top, function(a, b)
		return a.x < b.x
	end)

	-- Sort right points from top to bottom
	table.sort(state.right, function(a, b)
		return a.y < b.y
	end)

	-- Sort bottom points from right to left
	table.sort(state.bottom, function(a, b)
		return b.x < a.x
	end)

	-- Sort left points from bottom to top
	table.sort(state.left, function(a, b)
		return b.y < a.y
	end)
end

function love.mousepressed(x, y, button)
	-- Check if clicking buttons
	if button == 1 then -- Left click
		for _, btn in ipairs(state.buttons) do
			if x >= btn.x and x <= btn.x + btn.w and y >= btn.y and y <= btn.y + btn.h then
				if btn.mode == "export" then
					sortPoints() -- Sort before export
					exportToYAML()
				elseif btn.mode == "load" then
					importYAML()
				else
					state.mode = btn.mode
				end
				return
			end
		end
	end

	-- Left-drag an existing point (any edge or corner) to move it
	if button == 1 then
		local worldX = (x - state.offsetX) / state.scale
		local worldY = (y - state.offsetY) / state.scale
		local best, bestDist = nil, 12 / state.scale
		for _, name in ipairs({ "corners", "top", "right", "bottom", "left", "glares" }) do
			for i, p in ipairs(state[name]) do
				local d = math.sqrt((p.x - worldX) ^ 2 + (p.y - worldY) ^ 2)
				if d < bestDist then
					best, bestDist = { list = name, index = i }, d
				end
			end
		end
		state.moving = best
		return
	end

	-- Start dragging with middle mouse
	if button == 3 then -- Middle click
		state.dragging = true
		state.lastX = x
		state.lastY = y
		return
	end

	-- Add or delete points with right click
	if button == 2 then -- Right click
		local worldX = (x - state.offsetX) / state.scale
		local worldY = (y - state.offsetY) / state.scale
		local threshold = 10 / state.scale -- Deletion threshold in world units

		-- Delete point if shift is held
		if love.keyboard.isDown("lshift") or love.keyboard.isDown("rshift") then
			local points = state[state.mode]
			local indexToDelete = findClosestPoint(worldX, worldY, points, threshold)
			if indexToDelete then
				table.remove(points, indexToDelete)
			end
			return
		end

		-- Add point if shift is not held
		if state.mode == "corners" and #state.corners < 4 then
			table.insert(state.corners, { x = worldX, y = worldY })
		elseif state.mode == "top" then
			table.insert(state.top, { x = worldX, y = worldY })
		elseif state.mode == "right" then
			table.insert(state.right, { x = worldX, y = worldY })
		elseif state.mode == "bottom" then
			table.insert(state.bottom, { x = worldX, y = worldY })
		elseif state.mode == "left" then
			table.insert(state.left, { x = worldX, y = worldY })
		elseif state.mode == "glares" then
			table.insert(state.glares, { x = worldX, y = worldY })
		end
	end
end

function love.mousereleased(x, y, button)
	if button == 3 then -- Middle click
		state.dragging = false
	end
	if button == 1 then
		state.moving = nil
	end
end

function love.mousemoved(x, y)
	if state.moving then
		local p = state[state.moving.list][state.moving.index]
		p.x = (x - state.offsetX) / state.scale
		p.y = (y - state.offsetY) / state.scale
	end
	if state.dragging then
		state.offsetX = state.offsetX + (x - state.lastX)
		state.offsetY = state.offsetY + (y - state.lastY)
		state.lastX = x
		state.lastY = y
	end
end

function love.draw()
	-- Set up transform for pan and zoom
	love.graphics.push()
	love.graphics.translate(state.offsetX, state.offsetY)
	love.graphics.scale(state.scale)

	-- Draw image
	if state.image then
		love.graphics.setColor(1, 1, 1, 1)
		love.graphics.draw(state.image, 0, 0)
	end

	-- Draw corner points
	love.graphics.setColor(1, 0, 0, 1)
	for _, point in ipairs(state.corners) do
		love.graphics.circle("fill", point.x, point.y, 5 / state.scale)
	end

	-- Draw edge points and lines
	local function drawPoints(points, color)
		love.graphics.setColor(color[1], color[2], color[3], 1)
		for i, point in ipairs(points) do
			love.graphics.circle("fill", point.x, point.y, 3 / state.scale)
			if i > 1 then
				love.graphics.line(points[i - 1].x, points[i - 1].y, point.x, point.y)
			end
		end
	end

	if #state.corners >= 4 then
		-- Connect first and last points of each edge to corners
		local function connectToCorners(points, startCorner, endCorner)
			if #points > 0 then
				love.graphics.line(state.corners[startCorner].x, state.corners[startCorner].y, points[1].x, points[1].y)
				love.graphics.line(
					points[#points].x,
					points[#points].y,
					state.corners[endCorner].x,
					state.corners[endCorner].y
				)
			else
				love.graphics.line(
					state.corners[startCorner].x,
					state.corners[startCorner].y,
					state.corners[endCorner].x,
					state.corners[endCorner].y
				)
			end
		end

		drawPoints(state.top, { 0, 1, 0 })
		drawPoints(state.right, { 0, 0, 1 })
		drawPoints(state.bottom, { 1, 1, 0 })
		drawPoints(state.left, { 1, 0, 1 })

		connectToCorners(state.top, 1, 2)
		connectToCorners(state.right, 2, 3)
		connectToCorners(state.bottom, 3, 4)
		connectToCorners(state.left, 4, 1)
	end

	-- Glare centers: white X in a cyan ring
	for _, p in ipairs(state.glares) do
		local r = 8 / state.scale
		love.graphics.setColor(0, 1, 1, 1)
		love.graphics.circle("line", p.x, p.y, r * 1.5)
		love.graphics.setColor(1, 1, 1, 1)
		love.graphics.line(p.x - r, p.y - r, p.x + r, p.y + r)
		love.graphics.line(p.x - r, p.y + r, p.x + r, p.y - r)
	end

	love.graphics.pop()

	-- Draw UI elements
	for _, button in ipairs(state.buttons) do
		if button.mode == state.mode then
			love.graphics.setColor(0.8, 0.8, 0.8, 1)
		else
			love.graphics.setColor(0.6, 0.6, 0.6, 1)
		end
		love.graphics.rectangle("fill", button.x, button.y, button.w, 20)
		love.graphics.setColor(0, 0, 0, 1)
		love.graphics.print(button.text, button.x + 5, button.y + 5)
		button.h = 20 -- Store height for hit testing
	end

	-- Draw controls in bottom right
	love.graphics.setColor(1, 1, 1, 1)
	local controls = "LDrag: Move | RClick: Add | Shift+RClick: Del | Arrows/MMB: Pan | Wheel: Zoom"
	local fw = love.graphics.getFont():getWidth(controls)
	local fh = love.graphics.getFont():getHeight()
	love.graphics.print(controls, love.graphics.getWidth() - fw - 10, love.graphics.getHeight() - fh - 10)
end

function parseYAML(content)
	local result = {
		corners = {},
		top = {},
		right = {},
		bottom = {},
		left = {},
		glares = {},
	}

	local section = nil
	for line in content:gmatch("[^\r\n]+") do
		-- Remove leading/trailing whitespace
		line = line:match("^%s*(.-)%s*$")

		-- Check for section headers
		if line:match("^corners:") then
			section = "corners"
		elseif line:match("^top:") then
			section = "top"
		elseif line:match("^right:") then
			section = "right"
		elseif line:match("^bottom:") then
			section = "bottom"
		elseif line:match("^left:") then
			section = "left"
		elseif line:match("^glares:") then
			section = "glares"
		-- Parse points
		elseif line:match("^%s*-?%s*{") or line:match("^%s*[%w_]+:%s*{") then
			local x = tonumber(line:match("x:%s*([%d%.%-]+)"))
			local y = tonumber(line:match("y:%s*([%d%.%-]+)"))
			if x and y then
				if section == "corners" then
					-- For corners, we need to parse the position
					local pos = line:match("^%s*([%w_]+):")
					if pos == "top_left" then
						result.corners[1] = { x = x, y = y }
					elseif pos == "top_right" then
						result.corners[2] = { x = x, y = y }
					elseif pos == "bottom_right" then
						result.corners[3] = { x = x, y = y }
					elseif pos == "bottom_left" then
						result.corners[4] = { x = x, y = y }
					end
				else
					table.insert(result[section], { x = x, y = y })
				end
			end
		end
	end

	return result
end

function importYAML()
	-- Try to read the YAML file
	local content
	if state.yamlPath then
		content = readFile(state.yamlPath)
	else
		content = love.filesystem.read("crt_points.yaml")
	end
	if not content then
		print("No previous YAML file found")
		return
	end

	-- Parse the content
	local data = parseYAML(content)

	-- Update the state with the parsed data
	state.corners = data.corners
	state.top = data.top
	state.right = data.right
	state.bottom = data.bottom
	state.left = data.left
	state.glares = data.glares

	print("Points loaded from YAML file")
end

function exportToYAML()
	-- Start with corners
	local yaml = "corners:\n"
	if #state.corners >= 4 then
		yaml = yaml .. string.format("  top_left: {x: %.2f, y: %.2f}\n", state.corners[1].x, state.corners[1].y)
		yaml = yaml .. string.format("  top_right: {x: %.2f, y: %.2f}\n", state.corners[2].x, state.corners[2].y)
		yaml = yaml .. string.format("  bottom_right: {x: %.2f, y: %.2f}\n", state.corners[3].x, state.corners[3].y)
		yaml = yaml .. string.format("  bottom_left: {x: %.2f, y: %.2f}\n", state.corners[4].x, state.corners[4].y)
	end

	local function exportEdge(name, points)
		yaml = yaml .. name .. ":\n"
		for _, point in ipairs(points) do
			yaml = yaml .. string.format("  - {x: %.2f, y: %.2f}\n", point.x, point.y)
		end
	end

	exportEdge("top", state.top)
	exportEdge("right", state.right)
	exportEdge("bottom", state.bottom)
	exportEdge("left", state.left)
	exportEdge("glares", state.glares)

	if state.yamlPath then
		local f, err = io.open(state.yamlPath, "w")
		if not f then
			print("Failed to write file: " .. err)
			return
		end
		f:write(yaml)
		f:close()
		print("YAML exported to: " .. state.yamlPath)
		return
	end

	-- Save to file with absolute path
	local success, message = love.filesystem.write("crt_points.yaml", yaml)
	if not success then
		print("Failed to write file: " .. message)
	else
		print("YAML exported to: " .. love.filesystem.getSaveDirectory() .. "/crt_points.yaml")
	end
end
