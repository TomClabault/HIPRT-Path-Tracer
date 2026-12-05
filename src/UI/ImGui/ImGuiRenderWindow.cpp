/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#include "UI/ImGui/ImGuiRenderWindow.h"
#include "UI/RenderWindow.h"

#include <algorithm>
#include <cmath>

const char* ImGuiRenderWindow::TITLE							  = "Viewport";
const float ImGuiRenderWindow::REGION_SELECTION_MIN_SIZE		  = 2.0f;
const float ImGuiRenderWindow::REGION_SELECTION_OUTSIDE_DARKENING = 0.55f;

void ImGuiRenderWindow::set_render_window(RenderWindow* render_window)
{
	m_render_window = render_window;
}

void ImGuiRenderWindow::draw()
{
	ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
	ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
	ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));

	ImGui::Begin(ImGuiRenderWindow::TITLE, nullptr);

	// GetWindowContentRegion() to get the size without the title bar and other decorations.
	ImVec2 window_size = ImGui::GetContentRegionAvail();
	if (window_size.x != m_current_size.x || window_size.y != m_current_size.y)
		m_render_window->queue_resize(window_size.x, window_size.y);

	ImGui::Image((void*)(intptr_t)m_render_window->get_display_view_system()->m_fbo_texture, window_size, ImVec2(0, 1), ImVec2(1, 0));

	m_viewport_image_screen_min = ImGui::GetItemRectMin();
	m_viewport_image_screen_max = ImGui::GetItemRectMax();

	draw_region_selection_overlay();

	m_current_size = window_size;
	m_is_hovered   = ImGui::IsWindowHovered();

	ImGui::PopStyleVar(3);
	ImGui::End();
}

bool ImGuiRenderWindow::is_hovered() const
{
	return m_is_hovered;
}

ImVec2 ImGuiRenderWindow::get_size() const
{
	return m_current_size;
}

void ImGuiRenderWindow::begin_region_selection(float cursor_x, float cursor_y)
{
	m_region_selection_start = cursor_to_viewport_fraction(cursor_x, cursor_y);
	m_region_selection_end	 = m_region_selection_start;

	m_has_region_selection		 = false;
	m_is_selecting_region		 = true;
	m_region_selection_cancelled = false;
}

void ImGuiRenderWindow::update_region_selection(float cursor_x, float cursor_y)
{
	if (m_region_selection_cancelled)
		return;

	m_region_selection_end = cursor_to_viewport_fraction(cursor_x, cursor_y);
}

void ImGuiRenderWindow::end_region_selection(float cursor_x, float cursor_y)
{
	if (!m_region_selection_cancelled)
	{
		update_region_selection(cursor_x, cursor_y);

		// A click without a drag, or a drag of a few pixels, clears the selection
		m_has_region_selection = is_region_large_enough(m_region_selection_start, m_region_selection_end);
	}

	m_is_selecting_region		 = false;
	m_region_selection_cancelled = false;
}

void ImGuiRenderWindow::clear_region_selection()
{
	m_has_region_selection = false;

	// The mouse button that started the selection is still held down: the selection stays
	// "in progress" until it is released so that this button does not move the camera
	if (m_is_selecting_region)
		m_region_selection_cancelled = true;
}

bool ImGuiRenderWindow::has_region_selection() const
{
	return m_has_region_selection;
}

bool ImGuiRenderWindow::is_selecting_region() const
{
	return m_is_selecting_region;
}

void ImGuiRenderWindow::get_region_selection(ImVec2& min_fraction, ImVec2& max_fraction) const
{
	min_fraction = ImVec2(std::min(m_region_selection_start.x, m_region_selection_end.x), std::min(m_region_selection_start.y, m_region_selection_end.y));
	max_fraction = ImVec2(std::max(m_region_selection_start.x, m_region_selection_end.x), std::max(m_region_selection_start.y, m_region_selection_end.y));
}

ImVec2 ImGuiRenderWindow::cursor_to_viewport_fraction(float cursor_x, float cursor_y) const
{
	float viewport_width  = m_viewport_image_screen_max.x - m_viewport_image_screen_min.x;
	float viewport_height = m_viewport_image_screen_max.y - m_viewport_image_screen_min.y;
	if (viewport_width <= 0.0f || viewport_height <= 0.0f)
		return ImVec2(0.0f, 0.0f);

	// Clamped so that dragging the cursor out of the viewport selects up to its edge
	float fraction_x = std::clamp((cursor_x - m_viewport_image_screen_min.x) / viewport_width, 0.0f, 1.0f);
	float fraction_y = std::clamp((cursor_y - m_viewport_image_screen_min.y) / viewport_height, 0.0f, 1.0f);

	return ImVec2(fraction_x, fraction_y);
}

bool ImGuiRenderWindow::is_region_large_enough(ImVec2 corner_fraction_a, ImVec2 corner_fraction_b) const
{
	float viewport_width  = m_viewport_image_screen_max.x - m_viewport_image_screen_min.x;
	float viewport_height = m_viewport_image_screen_max.y - m_viewport_image_screen_min.y;

	float region_width_pixels  = std::abs(corner_fraction_b.x - corner_fraction_a.x) * viewport_width;
	float region_height_pixels = std::abs(corner_fraction_b.y - corner_fraction_a.y) * viewport_height;

	return region_width_pixels >= REGION_SELECTION_MIN_SIZE && region_height_pixels >= REGION_SELECTION_MIN_SIZE;
}

void ImGuiRenderWindow::draw_region_selection_overlay()
{
	// The selection is hidden while the camera moves: the image changes under it and the
	// darkening would only get in the way of seeing where the camera goes. It shows again,
	// unchanged, once the camera stops
	if (m_render_window->is_interacting())
		return;

	// The region being dragged is only shown once it is large enough, otherwise a simple
	// click would darken the whole viewport until the mouse button is released
	bool dragged_region_visible =
		m_is_selecting_region && !m_region_selection_cancelled && is_region_large_enough(m_region_selection_start, m_region_selection_end);
	if (!m_has_region_selection && !dragged_region_visible)
		return;

	ImVec2 min_fraction;
	ImVec2 max_fraction;
	get_region_selection(min_fraction, max_fraction);

	float viewport_width  = m_viewport_image_screen_max.x - m_viewport_image_screen_min.x;
	float viewport_height = m_viewport_image_screen_max.y - m_viewport_image_screen_min.y;

	ImVec2 region_screen_min =
		ImVec2(m_viewport_image_screen_min.x + min_fraction.x * viewport_width, m_viewport_image_screen_min.y + min_fraction.y * viewport_height);
	ImVec2 region_screen_max =
		ImVec2(m_viewport_image_screen_min.x + max_fraction.x * viewport_width, m_viewport_image_screen_min.y + max_fraction.y * viewport_height);

	ImU32 darkening_color = ImGui::ColorConvertFloat4ToU32(ImVec4(0.0f, 0.0f, 0.0f, REGION_SELECTION_OUTSIDE_DARKENING));
	ImU32 outline_color	  = IM_COL32(255, 255, 255, 200);

	ImDrawList* draw_list = ImGui::GetWindowDrawList();

	// Darkening the four bands of the viewport around the region: above, below, left and right of it
	draw_list->AddRectFilled(m_viewport_image_screen_min, ImVec2(m_viewport_image_screen_max.x, region_screen_min.y), darkening_color);
	draw_list->AddRectFilled(ImVec2(m_viewport_image_screen_min.x, region_screen_max.y), m_viewport_image_screen_max, darkening_color);
	draw_list->AddRectFilled(ImVec2(m_viewport_image_screen_min.x, region_screen_min.y), ImVec2(region_screen_min.x, region_screen_max.y), darkening_color);
	draw_list->AddRectFilled(ImVec2(region_screen_max.x, region_screen_min.y), ImVec2(m_viewport_image_screen_max.x, region_screen_max.y), darkening_color);

	draw_list->AddRect(region_screen_min, region_screen_max, outline_color);
}
