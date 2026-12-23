using System.Collections.Generic;
using Oculus.Interaction.HandGrab;
using Oculus.VR;
using UnityEngine;

/// <summary>
/// Simplified test controller for the "Expand" technique: the user positions a cursor
/// with the right-hand controller, adjusts a circular region via the thumbstick,
/// confirms with the A button to expand candidates, or cancels with B.
/// </summary>
public class ExpandSelectionController : MonoBehaviour
{
    [Header("References")]
    [SerializeField] private Transform panelAnchor;
    [SerializeField] private Material previewMaterial;
    [SerializeField] private Transform rightHandPointer;
    [SerializeField] private Transform cursorVisual;
    [SerializeField] private Transform circleVisual;
    [SerializeField] private LayerMask placementLayerMask = ~0;
    [SerializeField] private float maxRayDistance = 8f;

    [Header("Region Settings")]
    [SerializeField] private float minRegionRadius = 0.1f;
    [SerializeField] private float maxRegionRadius = 1.5f;
    [SerializeField] private float radiusAdjustSpeed = 1.0f;
    [SerializeField] private OVRInput.Axis2D radiusAxis = OVRInput.Axis2D.SecondaryThumbstick;
    [SerializeField] private OVRInput.Button confirmButton = OVRInput.Button.One; // A
    [SerializeField] private OVRInput.Button cancelButton = OVRInput.Button.Two;  // B
    [SerializeField] private KeyCode confirmKeyFallback = KeyCode.Return;
    [SerializeField] private KeyCode cancelKeyFallback = KeyCode.Backspace;

    [Header("Expanded Panel Layout")]
    [SerializeField] private float panelForwardOffset = 0.6f;
    [SerializeField] private float panelVerticalOffset = 0.0f;
    [SerializeField] private float panelItemSpacing = 0.25f;
    [SerializeField] private float panelRowHeight = 0.25f;

    private SimpleTestManager _manager;
    private DistanceHandGrabInteractor _interactor;
    private readonly List<GameObject> _regionObjects = new();
    private readonly List<GameObject> _expandedCopies = new();
    private Transform _panelRoot;
    private Vector3 _currentCenter;
    private float _currentRadius;
    private bool _hasValidCursor;

    public void Initialize(SimpleTestManager manager, DistanceHandGrabInteractor interactor)
    {
        _manager = manager;
        _interactor = interactor;
    }

    public void ProcessUpdate()
    {
        if (!CanUseExpandTechnique())
        {
            CleanupExpandedPanel();
            UpdateRegionVisuals(active:false);
            return;
        }

        UpdateCursor();
        UpdateRadius();
        UpdateRegionVisuals(active:_hasValidCursor);
        HandleConfirmationInput();
        HandlePanelInteractionInput();
    }

    private bool CanUseExpandTechnique()
    {
        return _manager != null &&
               _manager.IsExpandSession &&
               !_manager.IsCountingDown &&
               !_manager.IsWaitingForSessionTransition &&
               _manager.Objects != null &&
               _manager.Objects.Length > 0 &&
               rightHandPointer != null;
    }

    private void UpdateCursor()
    {
        _hasValidCursor = false;
        if (rightHandPointer == null)
        {
            return;
        }

        Ray ray = new Ray(rightHandPointer.position, rightHandPointer.forward);
        if (Physics.Raycast(ray, out RaycastHit hit, maxRayDistance, placementLayerMask, QueryTriggerInteraction.Ignore))
        {
            _currentCenter = hit.point;
            _hasValidCursor = true;
        }

        if (!_hasValidCursor && Camera.main != null)
        {
            Ray camRay = new Ray(Camera.main.transform.position, Camera.main.transform.forward);
            if (Physics.Raycast(camRay, out hit, maxRayDistance, placementLayerMask, QueryTriggerInteraction.Ignore))
            {
                _currentCenter = hit.point;
                _hasValidCursor = true;
            }
        }

        if (!_hasValidCursor)
        {
            return;
        }

        if (_currentRadius <= 0f)
        {
            _currentRadius = minRegionRadius;
        }
    }

    private void UpdateRadius()
    {
        if (!_hasValidCursor)
        {
            return;
        }

        Vector2 axis = OVRInput.Get(radiusAxis);
        float delta = axis.y;
        if (Mathf.Approximately(delta, 0f))
        {
            delta = Input.GetAxis("Mouse ScrollWheel");
        }
        _currentRadius = Mathf.Clamp(_currentRadius + delta * radiusAdjustSpeed * Time.deltaTime, minRegionRadius, maxRegionRadius);
    }

    private void CollectRegionObjects()
    {
        _regionObjects.Clear();
        if (_manager?.Objects == null)
        {
            return;
        }

        foreach (var obj in _manager.Objects)
        {
            if (obj == null)
            {
                continue;
            }

            float distance = Vector3.Distance(obj.transform.position, _currentCenter);
            if (distance <= _currentRadius)
            {
                _regionObjects.Add(obj);
            }
        }
    }

    private void UpdateRegionVisuals(bool active)
    {
        if (!active)
        {
            if (cursorVisual != null) cursorVisual.gameObject.SetActive(false);
            if (circleVisual != null) circleVisual.gameObject.SetActive(false);
            return;
        }

        if (cursorVisual != null)
        {
            cursorVisual.gameObject.SetActive(true);
            cursorVisual.position = _currentCenter;
        }
        if (circleVisual != null)
        {
            circleVisual.gameObject.SetActive(true);
            circleVisual.position = _currentCenter;
            float scale = Mathf.Max(_currentRadius * 2f, minRegionRadius * 2f);
            circleVisual.localScale = new Vector3(scale, circleVisual.localScale.y, scale);
        }
    }

    private void BuildExpandedPanel()
    {
        CleanupExpandedPanel();

        _panelRoot = new GameObject("ExpandPanelRoot").transform;
        Transform parent = panelAnchor != null ? panelAnchor : transform;
        _panelRoot.SetParent(parent, false);
        _panelRoot.position = DeterminePanelPosition(parent);
        _panelRoot.rotation = DeterminePanelRotation(parent);

        for (int i = 0; i < _regionObjects.Count; i++)
        {
            GameObject original = _regionObjects[i];
            GameObject clone = Instantiate(original, _panelRoot);
            clone.name = $"{original.name}_Expanded";
            PrepareCloneForPanel(clone);

            Vector3 localPos = GetPanelLocalPosition(i, _regionObjects.Count);
            clone.transform.localPosition = localPos;
            clone.transform.localRotation = Quaternion.identity;

            var panelItem = clone.GetComponent<ExpandPanelItem>();
            if (panelItem == null)
            {
                panelItem = clone.AddComponent<ExpandPanelItem>();
            }
            panelItem.Initialize(this, original);

            _expandedCopies.Add(clone);
        }

        Debug.Log($"[Expand] Expanded panel created with {_expandedCopies.Count} items.");
    }

    private Vector3 DeterminePanelPosition(Transform parent)
    {
        Vector3 forward = parent.forward;
        Vector3 up = Vector3.up;
        return parent.position + forward * panelForwardOffset + up * panelVerticalOffset;
    }

    private Quaternion DeterminePanelRotation(Transform parent)
    {
        Vector3 forward = parent.forward;
        if (forward.sqrMagnitude < Mathf.Epsilon && Camera.main != null)
        {
            forward = Camera.main.transform.forward;
        }
        return Quaternion.LookRotation(forward, Vector3.up);
    }

    private Vector3 GetPanelLocalPosition(int index, int totalCount)
    {
        int columns = Mathf.CeilToInt(Mathf.Sqrt(totalCount));
        int rows = Mathf.CeilToInt((float)totalCount / columns);

        int row = index / columns;
        int col = index % columns;

        float xOffset = (col - (columns - 1) * 0.5f) * panelItemSpacing;
        float yOffset = -(row) * panelRowHeight;

        return new Vector3(xOffset, yOffset, 0f);
    }

    private void PrepareCloneForPanel(GameObject clone)
    {
        foreach (var interactable in clone.GetComponentsInChildren<DistanceHandGrabInteractable>())
        {
            interactable.enabled = false;
        }

        foreach (var rb in clone.GetComponentsInChildren<Rigidbody>())
        {
            rb.isKinematic = true;
            rb.useGravity = false;
        }

        foreach (var collider in clone.GetComponentsInChildren<Collider>())
        {
            collider.isTrigger = true;
        }

        if (previewMaterial != null)
        {
            foreach (var renderer in clone.GetComponentsInChildren<Renderer>())
            {
                renderer.material = previewMaterial;
            }
        }
    }

    private void HandleConfirmationInput()
    {
        if (!_hasValidCursor)
        {
            return;
        }

        bool confirmPressed = OVRInput.GetDown(confirmButton) || Input.GetKeyDown(confirmKeyFallback);
        if (confirmPressed)
        {
            CollectRegionObjects();
            if (_regionObjects.Count == 0)
            {
                Debug.Log("[Expand] No objects in region.");
                return;
            }
            BuildExpandedPanel();
        }

        bool cancelPressed = OVRInput.GetDown(cancelButton) || Input.GetKeyDown(cancelKeyFallback);
        if (cancelPressed)
        {
            CleanupExpandedPanel();
            _regionObjects.Clear();
            Debug.Log("[Expand] Region reset.");
        }
    }

    private void HandlePanelInteractionInput()
    {
        if (_panelRoot == null)
        {
            return;
        }

        bool cancelPanel = OVRInput.GetDown(cancelButton) || Input.GetKeyDown(cancelKeyFallback);
        if (cancelPanel)
        {
            CleanupExpandedPanel();
            return;
        }

        for (int i = 0; i < _regionObjects.Count && i < 9; i++)
        {
            if (Input.GetKeyDown(KeyCode.Alpha1 + i))
            {
                ConfirmSelection(_regionObjects[i]);
                return;
            }
        }
    }

    public void HandleExpandedItemClicked(GameObject originalObject)
    {
        ConfirmSelection(originalObject);
    }

    private void ConfirmSelection(GameObject originalObject)
    {
        if (originalObject == null || _manager == null)
        {
            return;
        }

        _manager.RegisterExpandSelection(originalObject);
        CleanupExpandedPanel();
    }

    private void CleanupExpandedPanel()
    {
        if (_expandedCopies.Count == 0 && _panelRoot == null)
        {
            return;
        }

        foreach (var clone in _expandedCopies)
        {
            if (clone != null)
            {
                Destroy(clone);
            }
        }

        _expandedCopies.Clear();
        _regionObjects.Clear();

        if (_panelRoot != null)
        {
            Destroy(_panelRoot.gameObject);
            _panelRoot = null;
        }
        
        UpdateRegionVisuals(active:false);
    }
}

