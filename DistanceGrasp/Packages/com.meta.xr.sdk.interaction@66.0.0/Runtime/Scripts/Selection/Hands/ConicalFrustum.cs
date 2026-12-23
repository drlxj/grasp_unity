/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * Licensed under the Oculus SDK License Agreement (the "License");
 * you may not use the Oculus SDK except in compliance with the License,
 * which is provided at the time of installation or download, or which
 * otherwise accompanies this software in either electronic or hard copy form.
 *
 * You may obtain a copy of the License at
 *
 * https://developer.oculus.com/licenses/oculussdk/
 *
 * Unless required by applicable law or agreed to in writing, the Oculus SDK
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

using UnityEditor;
using UnityEngine;

namespace Oculus.Interaction
{
    public class ConicalFrustum : MonoBehaviour
    {
        [SerializeField]
        [Min(0f)]
        private float _minLength = 0f;

        [SerializeField]
        [Min(0f)]
        private float _maxLength = 10f;

        [SerializeField]
        [Min(0f)]
        private float _radiusStart = 0.03f;

        [SerializeField]
        [Range(0f, 90f)]
        private float _apertureDegrees = 20f;

        [SerializeField]
        [Tooltip("是否可视化从head到wrist的ray的end point（用圆点表示）")]
        private bool _visualizeHeadToWristRay = false;

        [SerializeField]
        [Tooltip("Ray的可视化长度（用于计算end point位置）")]
        private float _rayVisualizationLength = 10.0f;

        [SerializeField]
        [Tooltip("Head位置（用于可视化ray，如果为空则从AidFrustum获取）")]
        private Vector3 _headPosition;

        [SerializeField]
        [Tooltip("AidFrustum引用（用于获取head位置）")]
        private ConicalFrustum _aidFrustum;

        [SerializeField]
        [Tooltip("目标位置（物体位置，用于ray延伸）")]
        private Vector3 _targetPosition;

        private bool _hasHeadPosition = false;
        private bool _hasTargetPosition = false;

        public Pose Pose => this.transform.GetPose();

        /// <summary>
        /// 公共属性：启用/禁用ray的end point可视化（用圆点表示）
        /// </summary>
        public bool VisualizeHeadToWristRay
        {
            get { return _visualizeHeadToWristRay; }
            set 
            { 
                _visualizeHeadToWristRay = value;
                Debug.Log($"[ConicalFrustum] VisualizeHeadToWristRay set to {value} on {gameObject.name}");
            }
        }

        /// <summary>
        /// 公共属性：设置ray可视化长度（用于计算end point位置）
        /// </summary>
        public float RayVisualizationLength
        {
            get { return _rayVisualizationLength; }
            set { _rayVisualizationLength = value; }
        }

        /// <summary>
        /// 设置head位置，用于可视化ray
        /// </summary>
        public void SetHeadPosition(Vector3 headPosition)
        {
            _headPosition = headPosition;
            _hasHeadPosition = true;
        }

        /// <summary>
        /// 设置目标位置（物体位置），用于ray延伸
        /// </summary>
        public void SetTargetPosition(Vector3 targetPosition)
        {
            _targetPosition = targetPosition;
            _hasTargetPosition = true;
        }

        /// <summary>
        /// 设置AidFrustum引用，用于自动获取head位置
        /// </summary>
        public void SetAidFrustum(ConicalFrustum aidFrustum)
        {
            _aidFrustum = aidFrustum;
            if (_aidFrustum != null && _visualizeHeadToWristRay)
            {
                _headPosition = _aidFrustum.getPosition();
                _hasHeadPosition = true;
                Debug.Log($"[ConicalFrustum] SetAidFrustum: Head position = {_headPosition}");
            }
        }

        private void Start()
        {
            Debug.Log($"[ConicalFrustum] Start called on {gameObject.name}, _visualizeHeadToWristRay = {_visualizeHeadToWristRay}, _aidFrustum = {(_aidFrustum != null ? _aidFrustum.name : "null")}");
            
            // 如果启用了可视化但没有head位置，尝试从AidFrustum获取
            if (_visualizeHeadToWristRay && !_hasHeadPosition && _aidFrustum != null)
            {
                _headPosition = _aidFrustum.getPosition();
                _hasHeadPosition = true;
                Debug.Log($"[ConicalFrustum] Start: Auto-set head position from AidFrustum = {_headPosition}");
            }
            else if (_visualizeHeadToWristRay)
            {
                Debug.Log($"[ConicalFrustum] Start: Visualization enabled but no head position available. _hasHeadPosition={_hasHeadPosition}, _aidFrustum={(_aidFrustum != null ? _aidFrustum.name : "null")}");
                Debug.Log($"[ConicalFrustum] Start: To enable visualization, either:");
                Debug.Log($"[ConicalFrustum]   1. Set _visualizeHeadToWristRay = true in Inspector");
                Debug.Log($"[ConicalFrustum]   2. Set _aidFrustum reference in Inspector");
                Debug.Log($"[ConicalFrustum]   3. Call SetHeadPosition() or SetAidFrustum() from code");
            }
        }

        #region public properties
        public float MinLength
        {
            get
            {
                return _minLength;
            }
            set
            {
                _minLength = value;
            }
        }

        public float MaxLength
        {
            get
            {
                return _maxLength;
            }
            set
            {
                _maxLength = value;
            }
        }

        public float RadiusStart
        {
            get
            {
                return _radiusStart;
            }
            set
            {
                _radiusStart = value;
            }
        }

        public float ApertureDegrees
        {
            get
            {
                return _apertureDegrees;
            }
            set
            {
                _apertureDegrees = value;
            }
        }

        public Vector3 StartPoint
        {
            get
            {
                return this.transform.position + Direction * MinLength;
            }
        }

        public Vector3 EndPoint
        {
            get
            {
                return this.transform.position + Direction * MaxLength;
            }
        }

        public Vector3 Direction
        {
            get
            {
                return this.transform.forward;
            }
        }
        #endregion

        public bool IsPointInConeFrustum(Vector3 point)
        {
            //DrawConicalFrustum();

            Vector3 coneOriginToPoint = point - this.transform.position;
            Vector3 pointProjection = Vector3.Project(coneOriginToPoint, Direction);
            if(Vector3.Dot(pointProjection, Direction) < 0)
            {
                return false;
            }
            float pointLength = pointProjection.magnitude;

            if (pointLength < _minLength
                || pointLength > _maxLength)
            {
                return false;
            }

            float pointRadius = Vector3.Distance(Pose.position + pointProjection, point);
            return pointRadius <= ConeFrustumRadiusAtLength(pointLength);
        }

        public float ConeFrustumRadiusAtLength(float length)
        {
            float radiusEnd = _maxLength * Mathf.Tan(_apertureDegrees * Mathf.Deg2Rad);

            float lengthRatio = length / _maxLength;
            float radiusAtLength = Mathf.Lerp(_radiusStart, radiusEnd, lengthRatio);
            return radiusAtLength;
        }

        public bool HitsCollider(Collider collider, out float score, out Vector3 point)
        {
            /*
            NOTE:
            Project the frustum's center to the same x level as the object position, 
            only compute distance in yz plane
             */
            // Debug.Log("HitsCollider");

            Vector3 centerPosition = collider.bounds.center;
            Vector3 projectedCenter = Pose.position
                + Vector3.Project(centerPosition - Pose.position, Pose.forward);

            // Debug.Log($"Pose.position: {Pose.position}, Pose.forward: {Pose.forward}, projectedCenter: {projectedCenter}, centerPosition: {centerPosition}");
            // float distance = Vector3.Distance(centerPosition, Pose.position);
            // Debug.Log("Distance: " + distance);


            // The closest point to the bounding box of the attached collider.
            point = collider.ClosestPointOnBounds(projectedCenter);
            // Debug.Log($"point: {point}");

            if (!IsPointInConeFrustum(point))
            {
                score = 0f;
                return false;
            }

            Vector3 originToInteractable = point - Pose.position;
            // Debug.Log($"originToInteractable: {originToInteractable}");
            /* 
             * Vector3.Angle: Calculates the angle between vectors from and.
             * When normalized, a vector keeps the same direction but its length is 1.0,
             * so that the occlusion issue is considered.
            */
            float angleToInteractable = Vector3.Angle(originToInteractable.normalized, Pose.forward);
            // Reflects the direction of the object relative to the central axis of the viewing cone
            score = 1f - Mathf.Clamp01(angleToInteractable / _apertureDegrees);
            return true;
        }

        public Vector3 getForward()
        {
            return Pose.forward;
        }


        public Vector3 getPosition()
        {
            return Pose.position;
        }
            

        public bool HitsColliderGaussianPureHand(Collider collider, out float score, out Vector3 point)
        {   
            // get hand's(wrist) position and forward
            Vector3 handPosition = Pose.position + new Vector3(0, -0.4f, 0); // 向下移动0.4
            Vector3 handDirection = Pose.forward;
            // int circleResolution = 8;
            float sigma = 0.4f;

            // get obect center
            Vector3 centerPosition = collider.bounds.center;

            // calculate the intersection of hand and plane
            point = CalculateIntersection(handPosition, handDirection, centerPosition);

            // DrawPoint(point);

            // Debug.Log($"point++++: {point}");


            score = CalculateGaussianProbability(point, centerPosition, sigma);

            // Debug.Log($"score++++: {score}");

            //DrawGaussianCircle(centerPosition, circleResolution, sigma);

            if (score == 0)
            {
                return false;
            }

            return true;
        }

        public bool HitsColliderGaussianHeadHand(Vector3 headPosition, Collider collider, out float score, out Vector3 point)
        {   
            // get hand's(wrist) position and forward
            Vector3 handPosition = Pose.position;
            Vector3 headHandDirection = handPosition - headPosition;
            Vector3 normalizedHeadHandDirection = headHandDirection.normalized;
            Debug.Log($"headPosition: {headPosition}");

            // 可视化从wrist到head方向的ray的end point（用圆点表示）
            if (_visualizeHeadToWristRay)
            {
                SetHeadPosition(headPosition);
                // 如果有目标位置，使用它；否则使用固定长度
                Vector3? targetPos = _hasTargetPosition && _targetPosition != Vector3.zero 
                    ? _targetPosition 
                    : null;
                DrawHeadToWristRay(headPosition, targetPos, _rayVisualizationLength);
                // Debug.Log($"[ConicalFrustum] Drawing end point sphere for ray from wrist {Pose.position} to head {headPosition}");
            }

            // int circleResolution = 8;
            float sigma = 0.4f;

            // get object center
            Vector3 centerPosition = collider.bounds.center;

            // calculate the intersection of hand and plane
            point = CalculateIntersection(handPosition, normalizedHeadHandDirection, centerPosition);

            // DrawPoint(point);

            Debug.Log($"headPosition: {headPosition}");


            score = CalculateGaussianProbability(point, centerPosition, sigma);

            // Debug.Log($"score++++: {score}");

            //DrawGaussianCircle(centerPosition, circleResolution, sigma);

            if (score == 0)
            {
                return false;
            }

            return true;
        }

        public bool HitsColliderGaussianBodyHand(Vector3 bodyPosition, Collider collider, out float score, out Vector3 point)
        {   
            // get hand's(wrist) position and forward
            Vector3 handPosition = Pose.position + new Vector3(0, -0.4f, 0); // 向下移动0.4
            Vector3 bodyHandDirection = handPosition - bodyPosition;
            Vector3 normalizedBodyHandDirection = bodyHandDirection.normalized;

            // int circleResolution = 8;
            float sigma = 0.4f;

            // get obect center
            Vector3 centerPosition = collider.bounds.center;

            // calculate the intersection of hand and plane
            point = CalculateIntersection(handPosition, normalizedBodyHandDirection, centerPosition);

            // DrawPoint(point);



            score = CalculateGaussianProbability(point, centerPosition, sigma);

            // Debug.Log($"score++++: {score}");

            //DrawGaussianCircle(centerPosition, circleResolution, sigma);

            if (score == 0)
            {
                return false;
            }

            return true;
        }


        private Vector3 CalculateIntersection(Vector3 handPosition, Vector3 handDirection, Vector3 centerPosition)
        {
            float planeZ = centerPosition.z;


            float lambda = (planeZ - handPosition.z) / handDirection.z;
            float x = handPosition.x + lambda * handDirection.x;
            float z = centerPosition.z;
            float y = handPosition.y + lambda * handDirection.y;

            return new Vector3(x, y, planeZ); // return intersection
        }

        private float CalculateGaussianProbability(Vector3 point, Vector3 mean, float sigma)
        {
            float exponent = -0.5f * Mathf.Pow(Vector3.Distance(point, mean) / sigma, 2);
            return (1.0f / (Mathf.Sqrt(2 * Mathf.PI) * sigma)) * Mathf.Exp(exponent);
        }

        private void DrawPoint(Vector3 point)
        {
            GameObject sphere = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            Renderer renderer = sphere.GetComponent<MeshRenderer>();
            renderer.material.color = Color.red;
            sphere.transform.position = point;
            sphere.transform.localScale = new Vector3(0.05f, 0.05f, 0.05f); 
            Destroy(sphere, 0.2f);
        }

        /// <summary>
        /// 可视化从wrist到head方向的ray的end point，用圆点表示
        /// Ray的起点是wrist位置，方向是从head到wrist的方向，延伸到目标物体位置
        /// </summary>
        /// <param name="headPosition">Head的位置</param>
        /// <param name="targetPosition">目标物体位置（可选，如果提供则延伸到该位置）</param>
        /// <param name="rayLength">Ray的长度（仅在targetPosition未提供时使用）</param>
        public void DrawHeadToWristRay(Vector3 headPosition, Vector3? targetPosition = null, float rayLength = 10.0f)
        {
            Vector3 wristPosition = Pose.position;
            
            // 计算从head到wrist的方向向量（这是ray的方向）
            Vector3 headToWristDirection = (wristPosition - headPosition).normalized;
            
            // 确定ray的终点
            Vector3 endPoint;
            float actualLength;
            
            if (targetPosition.HasValue && targetPosition.Value != Vector3.zero)
            {
                // 如果有目标位置，计算从wrist到目标位置的距离
                Vector3 wristToTarget = targetPosition.Value - wristPosition;
                actualLength = wristToTarget.magnitude;
                
                // 沿着head到wrist的方向，延伸到目标位置的距离
                endPoint = wristPosition + headToWristDirection * actualLength;
            }
            else if (_hasTargetPosition && _targetPosition != Vector3.zero)
            {
                // 使用已设置的目标位置
                Vector3 wristToTarget = _targetPosition - wristPosition;
                actualLength = wristToTarget.magnitude;
                endPoint = wristPosition + headToWristDirection * actualLength;
            }
            else
            {
                // 如果没有目标位置，使用固定长度
                endPoint = wristPosition + headToWristDirection * rayLength;
                actualLength = rayLength;
            }
            
            // 绘制end point的圆点
            DrawEndPointSphere(endPoint);
        }

        private GameObject _endPointSphere;
        private void DrawEndPointSphere(Vector3 endPoint)
        {
            // 如果Sphere不存在，创建一个（参考红色圆圈的绘制方式）
            if (_endPointSphere == null)
            {
                _endPointSphere = GameObject.CreatePrimitive(PrimitiveType.Sphere);
                _endPointSphere.name = "HeadToWristRayEndPoint";
                Renderer renderer = _endPointSphere.GetComponent<MeshRenderer>();
                
                // 创建半透明材质，让绿色圆圈可以透过物体看到
                Material sphereMaterial = new Material(Shader.Find("Standard"));
                Color greenColor = Color.green;
                greenColor.a = 0.8f; // 设置透明度
                sphereMaterial.color = greenColor;
                
                // 设置为透明渲染模式
                sphereMaterial.SetFloat("_Mode", 3); // Transparent mode
                sphereMaterial.SetInt("_SrcBlend", (int)UnityEngine.Rendering.BlendMode.SrcAlpha);
                sphereMaterial.SetInt("_DstBlend", (int)UnityEngine.Rendering.BlendMode.OneMinusSrcAlpha);
                sphereMaterial.SetInt("_ZWrite", 0); // 禁用深度写入
                sphereMaterial.DisableKeyword("_ALPHATEST_ON");
                sphereMaterial.EnableKeyword("_ALPHABLEND_ON");
                sphereMaterial.DisableKeyword("_ALPHAPREMULTIPLY_ON");
                sphereMaterial.renderQueue = 3000; // Transparent queue
                
                renderer.material = sphereMaterial;
                
                _endPointSphere.transform.position = endPoint;
                _endPointSphere.transform.localScale = new Vector3(0.1f, 0.1f, 0.1f);
                
                Debug.Log($"[ConicalFrustum] Created end point sphere for ray visualization on {gameObject.name}");
            }

            // 更新Sphere的位置
            _endPointSphere.transform.position = endPoint;
            
            // 每2秒打印一次调试信息（避免日志过多）
            if (Time.time - _lastDebugLogTime > DEBUG_LOG_INTERVAL)
            {
                Debug.Log($"[ConicalFrustum] Drawing end point sphere at {endPoint}, Sphere active: {_endPointSphere.activeSelf}");
            }
        }

        private void DrawGaussianCircle(Vector3 center, int circleResolution, float sigma)
        {
            float step = 2 * Mathf.PI / circleResolution;

            for (int i = 0; i < circleResolution; i++)
            {
                float angle = i * step;

                Vector3 spherePosition = center + new Vector3(Mathf.Cos(angle), 0, Mathf.Sin(angle)) * sigma;

                GameObject sphere = GameObject.CreatePrimitive(PrimitiveType.Sphere);
                sphere.transform.position = spherePosition;
                sphere.transform.localScale = new Vector3(0.1f, 0.1f, 0.1f); 
            }
        }



        public Vector3 NearestColliderHit(Collider collider, out float score)
        {
            Vector3 centerPosition = collider.bounds.center;
            Vector3 projectedCenter = Pose.position
                + Vector3.Project(centerPosition - Pose.position, Pose.forward);
            Vector3 point = collider.ClosestPointOnBounds(projectedCenter);

            Vector3 originToInteractable = point - Pose.position;
            float vectorAngle = Vector3.Angle(originToInteractable.normalized, Pose.forward);
            score = 1f - Mathf.Clamp01(vectorAngle / _apertureDegrees);

            return point;
        }

        private float _lastDebugLogTime = 0f;
        private const float DEBUG_LOG_INTERVAL = 2f; // 每2秒打印一次调试信息

        private void Update()
        {
            // 每2秒打印一次调试信息（避免日志过多）
            if (Time.time - _lastDebugLogTime > DEBUG_LOG_INTERVAL)
            {
                _lastDebugLogTime = Time.time;
                Debug.Log($"[ConicalFrustum] Update: {gameObject.name}, _visualizeHeadToWristRay={_visualizeHeadToWristRay}, _hasHeadPosition={_hasHeadPosition}, _aidFrustum={(_aidFrustum != null ? _aidFrustum.name : "null")}, wristPos={Pose.position}");
            }

            if (_visualizeHeadToWristRay)
            {
                Vector3 headPos = Vector3.zero;
                bool hasValidHeadPos = false;

                // 优先使用已设置的head位置
                if (_hasHeadPosition)
                {
                    headPos = _headPosition;
                    hasValidHeadPos = true;
                }
                // 如果没有，尝试从AidFrustum获取
                else if (_aidFrustum != null)
                {
                    headPos = _aidFrustum.getPosition();
                    hasValidHeadPos = true;
                    _headPosition = headPos;
                    _hasHeadPosition = true;
                    Debug.Log($"[ConicalFrustum] Update: Got head position from AidFrustum = {headPos}");
                }

                // 如果有了有效的head位置，绘制end point圆点
                if (hasValidHeadPos)
                {
                    // 如果有目标位置，使用它；否则使用固定长度
                    Vector3? targetPos = _hasTargetPosition && _targetPosition != Vector3.zero 
                        ? _targetPosition 
                        : null;
                    DrawHeadToWristRay(headPos, targetPos, _rayVisualizationLength);
                }
                else
                {
                    // 如果没有head位置，隐藏Sphere
                    if (_endPointSphere != null)
                    {
                        _endPointSphere.SetActive(false);
                    }
                }
            }
            else
            {
                // 如果禁用了可视化，隐藏Sphere
                if (_endPointSphere != null)
                {
                    _endPointSphere.SetActive(false);
                }
            }
        }

        private void OnDestroy()
        {
            // 清理EndPoint Sphere GameObject
            if (_endPointSphere != null)
            {
                Destroy(_endPointSphere);
            }
        }

        private void OnDrawGizmosSelected()
        {
            // DrawConicalFrustum();
        }

        void DrawConicalFrustum()
        {
            Handles.color = Color.red;
            Handles.DrawSolidArc(transform.position, -transform.up, transform.forward, _apertureDegrees * 0.5f, _maxLength);

            float radiusEnd = ConeFrustumRadiusAtLength(_maxLength);
            Handles.DrawWireDisc(EndPoint, -transform.right, radiusEnd);

            float step = _maxLength / 10.0f;
            for (float t = step; t <= _maxLength; t += step)
            {
                float radius = ConeFrustumRadiusAtLength(t);
                Handles.DrawWireArc(transform.position, -transform.up, transform.position + transform.forward * t, _apertureDegrees * 0.5f, radius);
            }

            Handles.DrawWireDisc(transform.position, -transform.right, _radiusStart);
        }
    }
}
