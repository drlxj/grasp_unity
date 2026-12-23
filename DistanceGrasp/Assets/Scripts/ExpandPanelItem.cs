using UnityEngine;
using UnityEngine.EventSystems;

/// <summary>
/// Lightweight helper attached to expanded preview objects so that
/// pointer clicks (mouse, controller ray, etc.) can report back to
/// the <see cref="ExpandSelectionController"/>.
/// </summary>
public class ExpandPanelItem : MonoBehaviour, IPointerClickHandler
{
    private ExpandSelectionController _controller;
    private GameObject _sourceObject;

    public void Initialize(ExpandSelectionController controller, GameObject sourceObject)
    {
        _controller = controller;
        _sourceObject = sourceObject;
    }

    public void OnPointerClick(PointerEventData eventData)
    {
        NotifyController();
    }

    private void OnMouseDown()
    {
        // Fallback for editor testing without a dedicated pointer
        NotifyController();
    }

    private void NotifyController()
    {
        if (_controller == null || _sourceObject == null)
        {
            return;
        }

        _controller.HandleExpandedItemClicked(_sourceObject);
    }
}

