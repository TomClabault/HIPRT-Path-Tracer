/*
 * Copyright 2026 Tom Clabault. GNU GPL3 license.
 * GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt
 */

#ifndef IMGUI_RENDER_WINDOW_H
#define IMGUI_RENDER_WINDOW_H

#include "imgui.h"

class RenderWindow;

class ImGuiRenderWindow
{
public:
	static const char* TITLE;

	// A region selection smaller than this many screen pixels in width or height is a click, not a selection
	static const float REGION_SELECTION_MIN_SIZE;
	// Opacity of the black overlay drawn over the viewport outside of the selected region
	static const float REGION_SELECTION_OUTSIDE_DARKENING;

	void set_render_window(RenderWindow* render_window);

	void draw();

	bool is_hovered() const;
	ImVec2 get_size() const;

	/**
	 * Starts selecting a rectangular region of the viewport at the given cursor
	 * position (GLFW window coordinates). The previous selection, if any, is replaced
	 */
	void begin_region_selection(float cursor_x, float cursor_y);
	void update_region_selection(float cursor_x, float cursor_y);
	/**
	 * Ends the selection started with begin_region_selection(). If the selected
	 * rectangle is smaller than REGION_SELECTION_MIN_SIZE (the user only clicked),
	 * the selection is cleared
	 */
	void end_region_selection(float cursor_x, float cursor_y);
	/**
	 * Removes the selected region. If a selection is being dragged, it is cancelled
	 * and its mouse release will not select anything
	 */
	void clear_region_selection();

	/**
	 * Returns true if a region of the viewport is selected (a selection being dragged
	 * does not count until the mouse button is released)
	 */
	bool has_region_selection() const;
	/**
	 * Returns true between begin_region_selection() and end_region_selection(), even if
	 * the selection was cancelled in between: the mouse button that started the selection
	 * is held down and must not move the camera
	 */
	bool is_selecting_region() const;

	/**
	 * Returns the selected region as fractions in [0, 1] of the viewport size, with the
	 * origin at the top-left corner of the viewport. 'min_fraction' is the top-left corner
	 * of the region and 'max_fraction' its bottom-right corner
	 */
	void get_region_selection(ImVec2& min_fraction, ImVec2& max_fraction) const;

private:
	ImVec2 cursor_to_viewport_fraction(float cursor_x, float cursor_y) const;
	/**
	 * Returns true if the rectangle between the two given viewport fractions is at least
	 * REGION_SELECTION_MIN_SIZE screen pixels wide and high
	 */
	bool is_region_large_enough(ImVec2 corner_fraction_a, ImVec2 corner_fraction_b) const;

	void draw_region_selection_overlay();

	RenderWindow* m_render_window;

	ImVec2 m_current_size;
	bool m_is_hovered = false;

	// Screen position of the top-left and bottom-right corners of the viewport image.
	// Used to convert cursor positions to viewport fractions
	ImVec2 m_viewport_image_screen_min = ImVec2(0.0f, 0.0f);
	ImVec2 m_viewport_image_screen_max = ImVec2(0.0f, 0.0f);

	// Corners of the selected region as viewport fractions, top-left origin. The corners
	// are in the order the user dragged them: start isn't necessarily the top-left corner.
	//
	// Fractions instead of pixels keep the region on the same part of the viewport when the
	// window is resized or when the render resolution scale changes
	ImVec2 m_region_selection_start = ImVec2(0.0f, 0.0f);
	ImVec2 m_region_selection_end	= ImVec2(0.0f, 0.0f);

	bool m_has_region_selection		  = false;
	bool m_is_selecting_region		  = false;
	bool m_region_selection_cancelled = false;
};

#endif // #ifndef IMGUI_RENDER_WINDOW_H
