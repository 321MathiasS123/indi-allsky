from .generic import GenericFileTransfer
from .exceptions import AuthenticationFailure
from .exceptions import ConnectionFailure
from .exceptions import TransferFailure

from pathlib import Path
import ssl
import io
import socket
import time
import logging

logger = logging.getLogger('indi_allsky')


class paho_mqtt(GenericFileTransfer):
    def __init__(self, *args, **kwargs):
        super(paho_mqtt, self).__init__(*args, **kwargs)

        self._port = 1883

        self.mq_transport = None
        self.mq_hostname = None
        self.mq_auth = None
        self.mq_tls = None

        # Suppress spurious ERROR logs from paho-mqtt >= 2.2.0 when publish.multiple()
        # runs _loop() after disconnecting (MQTT_CS_DISCONNECTED)
        logging.getLogger('paho').setLevel(logging.CRITICAL)

        self._retries = 2
        self._retry_delay = 2.0


    @property
    def retries(self):
        return self._retries

    @retries.setter
    def retries(self, new_retries):
        self._retries = max(0, int(new_retries))


    def connect(self, *args, **kwargs):
        super(paho_mqtt, self).connect(*args, **kwargs)

        transport = kwargs['transport']
        protocol = kwargs['protocol']
        hostname = kwargs['hostname']
        username = kwargs['username']
        password = kwargs.get('password') if kwargs.get('password') else None
        tls = kwargs.get('tls')
        cert_bypass = kwargs.get('cert_bypass')


        self.mq_transport = transport
        self.mq_protocol = protocol
        self.mq_hostname = hostname


        if tls:
            self.mq_tls = {
                'ca_certs'    : '/etc/ssl/certs/ca-certificates.crt',
                'cert_reqs'   : ssl.CERT_REQUIRED,
                'insecure'    : False,
            }

            if cert_bypass:
                self.mq_tls['cert_reqs'] = ssl.CERT_NONE
                self.mq_tls['insecure'] = True



        if username:
            self.mq_auth = {
                'username' : username,
                'password' : password,
            }


    def close(self):
        super(paho_mqtt, self).close()


    def put(self, *args, **kwargs):
        super(paho_mqtt, self).put(*args, **kwargs)

        import paho.mqtt.enums
        from paho.mqtt import MQTTException


        local_file = kwargs['local_file']
        base_topic = kwargs['base_topic']
        qos        = kwargs['qos']
        mq_data    = kwargs['mq_data']
        image_topic = kwargs['image_topic']
        publish_image = kwargs['publish_image']

        local_file_p = Path(local_file) if local_file is not None else None


        message_list = list()

        # publish image
        if publish_image:
            with io.open(local_file_p, 'rb') as f_localfile:
                message_list.append({
                    'topic'    : '/'.join((base_topic, image_topic)),
                    'payload'  : f_localfile.read(),  # this requires paho-mqtt >= v2.0.0
                    'qos'      : qos,
                    'retain'   : True,
                })


        for k, v in mq_data.items():
            message_list.append({
                'topic'    : '/'.join((base_topic, k)),
                'payload'  : v,
                'qos'      : qos,
                'retain'   : kwargs.get('retain', True),
            })

        # message list can be empty when panorama publish happens and publish_image is off
        if not message_list:
            logger.warning('MQTT: no messages to publish for topic: %s', image_topic)
            return


        protocol = getattr(paho.mqtt.enums.MQTTProtocolVersion, self.mq_protocol)

        start = time.time()

        attempts = 1 + self._retries
        for attempt in range(1, attempts + 1):
            try:
                self._publish_multiple(message_list, protocol)
                break
            except (socket.gaierror, socket.timeout, ssl.SSLCertVerificationError, ConnectionRefusedError, OSError) as e:
                # socket.timeout is "timed out" (TCP connect or TLS handshake took too long)
                if isinstance(e, ssl.SSLCertVerificationError) or attempt >= attempts:
                    raise ConnectionFailure(str(e)) from e

                retry_delay = self._retry_delay * attempt
                logger.warning(
                    'MQTT connection to %s:%d failed (attempt %d/%d): %s - retrying in %0.1fs',
                    self.mq_hostname,
                    self._port,
                    attempt,
                    attempts,
                    str(e),
                    retry_delay,
                )
                time.sleep(retry_delay)
            except MQTTException as e:
                raise AuthenticationFailure(str(e)) from e
            except ValueError as e:
                raise TransferFailure(str(e)) from e

        upload_elapsed_s = time.time() - start
        local_file_size = local_file_p.stat().st_size if local_file_p else 0
        logger.info('File transferred in %0.4f s (%0.2f kB/s)', upload_elapsed_s, local_file_size / upload_elapsed_s / 1024)



    def _publish_multiple(self, message_list, protocol):
        # Equivalent to paho.mqtt.publish.multiple() but allows setting the
        # connect timeout, which multiple() hard-codes to 5 seconds
        import collections
        import paho.mqtt.client as mqtt
        from paho.mqtt import MQTTException


        msgs = collections.deque(message_list)


        def _do_publish(client):
            message = msgs.popleft()
            client.publish(**message)


        def _on_connect(client, userdata, flags, reason_code, properties):
            if reason_code.is_failure:
                raise MQTTException(mqtt.connack_string(reason_code))

            if msgs:
                _do_publish(client)
            else:
                client.disconnect()


        def _on_publish(client, userdata, mid, reason_codes, properties):
            if not msgs:
                client.disconnect()
            else:
                _do_publish(client)


        client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id='',
            protocol=protocol,
            transport=self.mq_transport,
        )
        client.enable_logger()
        client.on_connect = _on_connect
        client.on_publish = _on_publish
        client.connect_timeout = self._connect_timeout


        if self.mq_auth:
            client.username_pw_set(self.mq_auth['username'], self.mq_auth['password'])


        if self.mq_tls:
            tls = dict(self.mq_tls)  # do not modify the original
            insecure = tls.pop('insecure', False)
            client.tls_set(**tls)

            if insecure:
                client.tls_insecure_set(insecure)


        client.connect(self.mq_hostname, self._port, keepalive=60)
        client.loop_forever()
