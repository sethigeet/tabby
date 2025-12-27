local M = {}

-- --- CONFIGURATION ---
local config = {
  url = "http://127.0.0.1:8080/v1/completions",
  max_tokens = 5,
  temperature = 0.1,
  debounce_ms = 150,
  accept_key = "<C-y>",
  dismiss_key = "<Esc>",
}

-- --- STATE ---
local ns_id = vim.api.nvim_create_namespace("MyGhostText")
local suggestion_cache = { text = "", row = -1, col = -1 }
local timer = assert(vim.uv.new_timer(), "Failed to create timer")
local job = nil -- Track the current curl job to cancel if needed

local function cancel_current_job()
  if job then
    if not job:is_closing() then job:close() end
    job = nil
  end
end

local function clear_ghost_text()
  vim.api.nvim_buf_clear_namespace(0, ns_id, 0, -1)
  suggestion_cache = { text = "", row = -1, col = -1 }
end

local function remove_common_suffix(str, suggestion)
  if str == "" or suggestion == "" then return suggestion end

  local str_len = #str
  local suggestion_len = #suggestion
  local shorter_len = math.min(str_len, suggestion_len)

  local matching = 0
  for i = 1, shorter_len do
    local str_char = string.sub(str, str_len - i + 1, str_len - i + 1)
    local suggestion_char = string.sub(suggestion, suggestion_len - i + 1, suggestion_len - i + 1)

    if str_char == suggestion_char then
      matching = matching + 1
    else
      break
    end
  end

  if matching == 0 then return suggestion end

  return string.sub(suggestion, 1, suggestion_len - matching)
end

local function render_ghost_text(text, row, col)
  -- Safety check: ensure cursor hasn't moved while we were waiting for network
  local cursor = vim.api.nvim_win_get_cursor(0)
  local current_row, current_col = cursor[1] - 1, cursor[2]

  if current_row ~= row or current_col ~= col then
    return -- User moved; discard old suggestion
  end

  -- Sanitize: Remove newlines from the start if any
  if text == "" then return end

  -- Store in cache so we can "accept" it later
  suggestion_cache = { text = text, row = row, col = col }

  -- Render using Virtual Text

  local lines = vim.split(text, "\n", { plain = true })
  if #lines == 0 then return end

  local cursor_col = vim.fn.col(".")
  local cursor_line = vim.fn.line(".") - 1
  local current_line = vim.api.nvim_buf_get_lines(0, cursor_line, cursor_line + 1, false)[1]
  local text_after_cursor = string.sub(current_line, cursor_col)

  local suggestion_line1 = lines[1]
  if #lines == 1 then
    suggestion_line1 = remove_common_suffix(text_after_cursor, suggestion_line1)
    -- local suggest_text = remove_common_suffix(text_after_cursor, suggestion.text)
  end

  local has_control_chars = string.find(suggestion_line1, "%c") ~= nil or #lines > 1
  local extmark = {
    virt_text = { { suggestion_line1, "Comment" } },
    -- inline does not support system control characters
    virt_text_pos = has_control_chars and "eol" or "inline",
    hl_mode = "replace",
  }

  if has_control_chars then extmark.virt_text_win_col = vim.fn.virtcol(".") - 1 end

  if #lines > 1 then
    extmark.virt_lines = {}
    for i = 2, #lines do
      extmark.virt_lines[i - 1] = { { lines[i], "Comment" } }
    end
  end

  vim.api.nvim_buf_set_extmark(0, ns_id, cursor_line, cursor_col - 1, extmark)
end

local function fetch_suggestion()
  -- Get current context
  local buf = vim.api.nvim_get_current_buf()
  local cursor = vim.api.nvim_win_get_cursor(0)
  local row, col = cursor[1] - 1, cursor[2]

  local lines = vim.api.nvim_buf_get_lines(buf, 0, -1, false)
  if #lines == 0 then return end

  -- Construct Prefix and Suffix
  -- We split the current line at the cursor column
  local cur_line = lines[row + 1]
  local prefix_lines = vim.list_slice(lines, 1, row)
  local suffix_lines = vim.list_slice(lines, row + 2, #lines)

  local line_prefix = string.sub(cur_line, 1, col)
  local line_suffix = string.sub(cur_line, col + 1)

  table.insert(prefix_lines, line_prefix)
  table.insert(suffix_lines, 1, line_suffix)

  local prefix_text = table.concat(prefix_lines, "\n")
  local suffix_text = table.concat(suffix_lines, "\n")

  -- Prepare JSON Payload
  local payload = {
    prompt = prefix_text,
    suffix = suffix_text,
    max_tokens = config.max_tokens,
    temperature = config.temperature,
    stop = { "<|endoftext|>" },
  }

  -- Send Request via Curl (Async)
  cancel_current_job() -- Cancel previous typing request

  -- Using 'vim.system' (Neovim 0.10+) is cleaner, but 'uv.spawn' is universal.
  -- We'll use a simple curl command.
  local json_payload = vim.json.encode(payload)

  vim.system({
    "curl",
    "-s",
    "-X",
    "POST",
    config.url,
    "-H",
    "Content-Type: application/json",
    "-d",
    json_payload,
  }, { text = true }, function(obj)
    -- This callback runs in a background thread, so we must schedule the UI update
    vim.schedule(function()
      if obj.code ~= 0 then return end -- Curl failed

      local success, response = pcall(vim.json.decode, obj.stdout)
      if not success or not response or not response.choices then return end

      local completion = response.choices[1].text
      if completion and #completion > 0 then render_ghost_text(completion, row, col) end
    end)
  end)
end

local function trigger_debounce()
  clear_ghost_text() -- Clear old suggestion immediately while typing
  timer:stop()
  timer:start(config.debounce_ms, 0, vim.schedule_wrap(fetch_suggestion))
end

function M.accept()
  if suggestion_cache.text == "" then return end

  -- Capture values now before the schedule runs
  local row = suggestion_cache.row
  local col = suggestion_cache.col
  local text = suggestion_cache.text

  -- FIX: Wrap the actual buffer editing in schedule() to bypass E565
  vim.schedule(function()
    -- Check if line still exists to prevent errors if you deleted lines quickly
    local success, current_line = pcall(vim.api.nvim_get_current_line)
    if not success then return end

    local bufnr = vim.api.nvim_get_current_buf()

    -- only utf encodings are supported
    local encoding = vim.api.nvim_get_option_value("fileencoding", { buf = bufnr })
    if not encoding or encoding == "" or encoding ~= "utf-8" or encoding ~= "utf-16" or encoding ~= "utf-32" then
      encoding = vim.api.nvim_get_option_value("encoding", { scope = "global" })

      if not encoding or encoding == "" or encoding ~= "utf-8" or encoding ~= "utf-16" or encoding ~= "utf-32" then
        encoding = "utf-8"
      end
    end

    local lines = vim.split(text, "\n")

    -- Insert text at cursor
    local range = {}
    range.start = {}
    range["end"] = {}
    range.start.line = row
    range["end"].line = row
    range.start.character = col
    if #lines == 1 then
      range["end"].character = col + 1
    else
      range["end"].character = string.len(current_line)
    end
    vim.lsp.util.apply_text_edits({ { range = range, newText = text } }, bufnr, encoding)

    -- Move cursor
    vim.api.nvim_win_set_cursor(0, { row + #lines, col + #lines[#lines] })

    -- Clean up
    clear_ghost_text()
  end)
end

function M.setup(user_config)
  if user_config then config = vim.tbl_deep_extend("force", config, user_config) end

  -- Autocommand: Trigger on text change in Insert Mode
  vim.api.nvim_create_autocmd("TextChangedI", {
    callback = trigger_debounce,
  })

  -- Autocommand: Clear when leaving insert mode
  vim.api.nvim_create_autocmd("InsertLeave", {
    callback = clear_ghost_text,
  })

  -- Keymap: Accept
  vim.keymap.set("i", config.accept_key, function()
    if suggestion_cache.text ~= "" then
      M.accept()
    else
      -- Fallback to normal key if no suggestion
      return vim.api.nvim_replace_termcodes(config.accept_key, true, true, true)
    end
  end, { expr = true, silent = true })

  -- Keymap: Dismiss
  vim.keymap.set("i", config.dismiss_key, function()
    if suggestion_cache.text ~= "" then
      clear_ghost_text()
    else
      -- Fallback to normal key if no suggestion
      return vim.api.nvim_replace_termcodes(config.dimiss_key, true, true, true)
    end
  end, { expr = true, silent = true })
end

M.setup({
  url = "http://192.168.1.24:8080/v1/completions",
})

return M
