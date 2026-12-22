"""
a11: тонкий мост ROS 2 -> входной слой HVWE (необязательный; rclpy не нужен для остального пакета).
Темы: sensor_msgs/Image + sensor_msgs/CameraInfo (на камеру), sensor_msgs/Imu, при наличии — nav_msgs/Odometry
(как ещё один источник позы). Конвертация в сообщения hvwe_adapters.sensors; дальше — тот же конвейер, что для файла/камеры.

Заготовка (не проверялась на живом ROS): подписки и перевод сообщений; синхронизация камер — message_filters
ApproximateTimeSynchronizer. Использование:
    bridge = Ros2Bridge(["/cam_left/image_raw", "/cam_right/image_raw"], imu_topic="/imu/data")
    for images in bridge.frames(): ...   # список sensors.Image, как FrameSet
"""
import queue

import numpy as np

from .sensors import CameraInfo, Header, Image, Imu


class Ros2Bridge:
    def __init__(self, image_topics, info_topics=None, imu_topic=None, node_name="hvwe_bridge"):
        try:
            import rclpy
            from cv_bridge import CvBridge
            from message_filters import ApproximateTimeSynchronizer, Subscriber
            from sensor_msgs.msg import CameraInfo as RosInfo, Image as RosImage, Imu as RosImu
        except ImportError as e:                       # нет ROS 2 — понятная ошибка, остальной HVWE работает
            raise ImportError("Ros2Bridge нужен ROS 2 (rclpy, cv_bridge, message_filters)") from e
        rclpy.init(args=None)
        self.node, self.cvb, self.q, self.imu_q = rclpy.create_node(node_name), CvBridge(), queue.Queue(maxsize=2), queue.Queue()
        self.infos = {}
        for k, t in enumerate(info_topics or [x.rsplit("/", 1)[0] + "/camera_info" for x in image_topics]):
            self.node.create_subscription(RosInfo, t, lambda m, k=k: self.infos.__setitem__(k, m), 10)
        subs = [Subscriber(self.node, RosImage, t) for t in image_topics]
        sync = ApproximateTimeSynchronizer(subs, queue_size=10, slop=0.02)
        sync.registerCallback(self._on_images)
        if imu_topic:
            self.node.create_subscription(RosImu, imu_topic, self._on_imu, 200)
        self.rclpy = rclpy

    @staticmethod
    def _stamp(m):
        return m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec

    def _on_images(self, *msgs):
        ims = []
        for k, m in enumerate(msgs):
            ci = self.infos.get(k)
            info = None if ci is None else CameraInfo(ci.width, ci.height, np.array(ci.k).reshape(3, 3), np.array(ci.d), ci.header.frame_id)
            ims.append(Image(Header(self._stamp(m), m.header.frame_id), self.cvb.imgmsg_to_cv2(m, "rgb8"), info))
        if self.q.full():
            self.q.get_nowait()                           # всегда свежий кадр
        self.q.put(ims)

    def _on_imu(self, m):
        self.imu_q.put(Imu(Header(self._stamp(m), m.header.frame_id),
                           np.array([m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z]),
                           np.array([m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z])))

    def frames(self):
        while self.rclpy.ok():
            self.rclpy.spin_once(self.node, timeout_sec=0.05)
            try:
                yield self.q.get_nowait()
            except queue.Empty:
                continue

    def imu_until(self, t):
        out = []
        while not self.imu_q.empty() and self.imu_q.queue[0].header.stamp <= t:
            out.append(self.imu_q.get_nowait())
        return out
